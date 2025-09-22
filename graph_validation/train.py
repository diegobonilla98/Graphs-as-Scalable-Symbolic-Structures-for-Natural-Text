import io
import os
import re
import glob
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score

from sentence_transformers import SentenceTransformer

import networkx as nx


class _FallbackEncoder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    @torch.no_grad()
    def encode_texts(self, texts: List[str], is_query: bool = False, batch_size: int = 64) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=batch_size, show_progress_bar=False))


def build_text_encoder(prefer_qwen: bool = True):
    if prefer_qwen:
        try:
            from text_similarity import TextSimilarityMeasurer
            enc = TextSimilarityMeasurer()
            class _Wrap:
                @torch.no_grad()
                def encode_texts(self, texts: List[str], is_query: bool = False, batch_size: int = 64) -> np.ndarray:
                    return np.asarray(enc.encode_texts(texts, is_query=is_query))
            return _Wrap()
        except Exception as e:
            print(f"[warn] Could not import TextSimilarityMeasurer ({e}). Falling back to MiniLM.")
    return _FallbackEncoder()


NODE_LABEL_KEYS = ["label", "name", "title"]
NODE_TYPE_KEYS  = ["type", "node_type", "category", "class"]
EDGE_REL_KEYS   = ["label", "relation", "rel", "predicate", "type", "edge_type"]


def _first_key(attrs: Dict, keys: List[str], default: Optional[str] = None) -> Optional[str]:
    for k in keys:
        if k in attrs and attrs[k] not in (None, "", "None"):
            return str(attrs[k])
    return default


def flatten_attrs(attrs: Dict, skip_keys: Iterable[str]) -> str:
    items = []
    for k, v in sorted(attrs.items()):
        if k in skip_keys:
            continue
        if v is None or str(v).strip() == "":
            continue
        items.append(f"{k}={v}")
    return ", ".join(items)


def node_text_from_attrs(node_id: str, attrs: Dict) -> Tuple[str, str]:
    label = _first_key(attrs, NODE_LABEL_KEYS, default=str(node_id))
    ntype = _first_key(attrs, NODE_TYPE_KEYS, default="")
    rest = flatten_attrs(attrs, skip_keys=set(NODE_LABEL_KEYS + NODE_TYPE_KEYS))
    if ntype and rest:
        text = f"{label} [TYPE={ntype}] {rest}"
    elif ntype:
        text = f"{label} [TYPE={ntype}]"
    elif rest:
        text = f"{label} {rest}"
    else:
        text = f"{label}"
    return text.strip(), ntype or ""


def edge_rel_from_attrs(attrs: Dict) -> str:
    rel = _first_key(attrs, EDGE_REL_KEYS, default="related_to")
    return str(rel)


def _sanitize_gexf_bytes(raw: bytes) -> bytes | None:
    if raw is None:
        return None
    data = raw.strip()
    if not data:
        return None

    # Keep only the first <gexf ...> ... </gexf> block (fixes "junk after document element")
    lower = data.lower()
    start = lower.find(b"<gexf")
    end = lower.rfind(b"</gexf>")
    if start != -1 and end != -1 and end > start:
        data = data[start:end + len(b"</gexf>")]

    # Force all attribute types to string to avoid int()/float() coercion crashes
    data = re.sub(rb'type="(integer|long|float|double|boolean)"', b'type="string"', data)

    return data


def robust_read_gexf(path: str):
    """
    Tries normal parse first; on failure sanitizes XML and forces string-typed attrs and node IDs.
    Returns a NetworkX graph or None.
    """
    try:
        # Force node IDs as strings to avoid int() on weird IDs
        return nx.read_gexf(path, node_type=str)
    except Exception:
        try:
            with open(path, "rb") as f:
                raw = f.read()
            sanitized = _sanitize_gexf_bytes(raw)
            if not sanitized:
                raise ValueError("empty-or-unparseable GEXF after sanitize")

            bio = io.BytesIO(sanitized)
            return nx.read_gexf(bio, node_type=str)
        except Exception as e2:
            print(f"[warn] Failed to read {path}: {e2}")
            return None


@dataclass
class Triple:
    u_text: str
    u_type: str
    r_text: str
    v_text: str
    v_type: str
    label: int


class GraphCorpus:
    def __init__(self, data_glob: str):
        self.paths = sorted(glob.glob(data_glob))
        if not self.paths:
            raise FileNotFoundError(f"No GEXF files found for pattern: {data_glob}")
        self.graphs: List[Dict] = []

    def load(self):
        self.graphs.clear()
        for p in self.paths:
            G = robust_read_gexf(p)
            if G is None:
                continue

            nodes: Dict[str, Dict] = {}
            for nid, attrs in G.nodes(data=True):
                t, tp = node_text_from_attrs(nid, attrs or {})
                nodes[nid] = {"text": t, "type": tp}

            edges: List[Tuple[str,str,str]] = []
            for u, v, attrs in G.edges(data=True):
                r = edge_rel_from_attrs(attrs or {})
                edges.append((u, r, v))

            if not nodes or not edges:
                continue

            self.graphs.append({
                "graph_id": os.path.splitext(os.path.basename(p))[0],
                "nodes": nodes,
                "edges": edges,
            })
        print(f"Loaded {len(self.graphs)} graphs.")

    def all_texts(self) -> Tuple[List[str], List[str]]:
        node_texts, rel_texts = set(), set()
        for g in self.graphs:
            for nid, nd in g["nodes"].items():
                node_texts.add(nd["text"]) 
            for (_, r, _) in g["edges"]:
                rel_texts.add(r)
        return sorted(node_texts), sorted(rel_texts)


class TripleDataset(Dataset):
    def __init__(self, graphs: List[Dict], neg_per_pos: int = 8, seed: int = 1337, text_to_vec: Optional[Dict[str, np.ndarray]] = None, rel_text_to_vec: Optional[Dict[str, np.ndarray]] = None):
        self.examples: List[Triple] = []
        self.text_to_vec = text_to_vec
        self.rel_text_to_vec = rel_text_to_vec
        rng = random.Random(seed)
        for g in graphs:
            nodes = g["nodes"]
            edges = g["edges"]
            if not nodes or not edges:
                continue

            type_to_ids: Dict[str, List[str]] = {}
            for nid, nd in nodes.items():
                tp = nd["type"] or ""
                type_to_ids.setdefault(tp, []).append(nid)

            rel_vocab = list({r for _, r, _ in edges})

            def pick_hard_same_type(anchor_id: str, anchor_type: str, nodes, type_to_ids):
                pool = type_to_ids.get(anchor_type or "", list(nodes.keys()))
                if not pool or self.text_to_vec is None:
                    return None
                a_text = nodes[anchor_id]["text"]
                a_vec  = self.text_to_vec.get(a_text)
                if a_vec is None:
                    return None
                best, best_sim = None, -1.0
                a_norm = float(np.linalg.norm(a_vec) + 1e-8)
                for cand in pool:
                    if cand == anchor_id:
                        continue
                    c_text = nodes[cand]["text"]
                    c_vec  = self.text_to_vec.get(c_text)
                    if c_vec is None:
                        continue
                    sim = float(np.dot(a_vec, c_vec) / ((np.linalg.norm(c_vec)+1e-8) * a_norm))
                    if sim > best_sim:
                        best, best_sim = cand, sim
                return best

            def pick_hard_rel(r: str, rel_vocab: List[str]):
                if self.rel_text_to_vec is None or len(rel_vocab) <= 1:
                    return None
                rv = self.rel_text_to_vec.get(r)
                if rv is None:
                    return None
                rnorm = float(np.linalg.norm(rv) + 1e-8)
                best, best_sim = None, -1.0
                for cand in rel_vocab:
                    if cand == r:
                        continue
                    cv = self.rel_text_to_vec.get(cand)
                    if cv is None:
                        continue
                    sim = float(np.dot(rv, cv) / ((np.linalg.norm(cv)+1e-8) * rnorm))
                    if sim > best_sim:
                        best, best_sim = cand, sim
                return best

            for (u, r, v) in edges:
                u_text = nodes[u]["text"]
                v_text = nodes[v]["text"]
                u_type = nodes[u]["type"]
                v_type = nodes[v]["type"]
                self.examples.append(Triple(u_text, u_type, r, v_text, v_type, 1))

                for _ in range(neg_per_pos):
                    neg_kind = rng.choice(["head", "tail", "rel"])
                    if neg_kind == "head":
                        pool = type_to_ids.get(u_type or "", list(nodes.keys()))
                        cand = None
                        if rng.random() < 0.5:
                            cand = pick_hard_same_type(u, u_type, nodes, type_to_ids)
                        if cand is None:
                            cand = rng.choice(pool)
                        if cand == u:
                            cand = rng.choice(list(nodes.keys()))
                        u_neg_text = nodes[cand]["text"]
                        self.examples.append(Triple(u_neg_text, nodes[cand]["type"], r, v_text, v_type, 0))
                    elif neg_kind == "tail":
                        pool = type_to_ids.get(v_type or "", list(nodes.keys()))
                        cand = None
                        if rng.random() < 0.5:
                            cand = pick_hard_same_type(v, v_type, nodes, type_to_ids)
                        if cand is None:
                            cand = rng.choice(pool)
                        if cand == v:
                            cand = rng.choice(list(nodes.keys()))
                        v_neg_text = nodes[cand]["text"]
                        self.examples.append(Triple(u_text, u_type, r, v_neg_text, nodes[cand]["type"], 0))
                    else:
                        r_neg = None
                        if rng.random() < 0.8:
                            r_neg = pick_hard_rel(r, rel_vocab)
                        if not r_neg:
                            if len(rel_vocab) > 1:
                                cand = [x for x in rel_vocab if x != r]
                                r_neg = rng.choice(cand) if cand else r + "_neg"
                            else:
                                r_neg = r + "_neg"
                        self.examples.append(Triple(u_text, u_type, r_neg, v_text, v_type, 0))

        rng.shuffle(self.examples)
        print(f"Built dataset with {len(self.examples)} triples (pos+neg).")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class EmbeddingCache:
    def __init__(self, encoder, batch_size: int = 256):
        self.encoder = encoder
        self.cache: Dict[str, np.ndarray] = {}
        self.batch_size = batch_size

    @torch.no_grad()
    def encode_unique(self, texts: List[str]):
        texts = [t.strip() for t in texts if t and t.strip()]
        todo = [t for t in texts if t not in self.cache]
        if not todo:
            return
        for i in range(0, len(todo), self.batch_size):
            chunk = todo[i:i+self.batch_size]
            emb = self.encoder.encode_texts(chunk, is_query=False, batch_size=self.batch_size)
            for t, e in zip(chunk, emb):
                self.cache[t] = e.astype(np.float32)

    def get(self, text: str) -> np.ndarray:
        if text not in self.cache:
            emb = self.encoder.encode_texts([text], is_query=False, batch_size=1)[0]
            self.cache[text] = emb.astype(np.float32)
        return self.cache[text]


def collate_triples(batch: List[Triple], emb_cache: EmbeddingCache, device: torch.device):
    u = np.stack([emb_cache.get(ex.u_text) for ex in batch], axis=0)
    v = np.stack([emb_cache.get(ex.v_text) for ex in batch], axis=0)
    r = np.stack([emb_cache.get(ex.r_text) for ex in batch], axis=0)

    def _l2n(x):
        n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
        return x / n
    u, v, r = _l2n(u), _l2n(v), _l2n(r)

    absdiff = np.abs(u - v)
    hadamard = u * v
    bilin = np.sum(u * r * v, axis=1, keepdims=True)
    feats = np.concatenate([u, v, r, absdiff, hadamard, bilin], axis=1)

    y = np.array([ex.label for ex in batch], dtype=np.float32)

    feats = torch.from_numpy(feats).to(device)
    y = torch.from_numpy(y).to(device)
    return feats, y


class TripleValidator(nn.Module):
    def __init__(self, dim: int, hidden: int = 512, pdrop: float = 0.1):
        super().__init__()
        in_dim = 5 * dim + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(pdrop),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(pdrop),
            nn.Linear(hidden, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


@dataclass
class TrainConfig:
    data_glob: str
    batch_size: int = 256
    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    neg_per_pos: int = 8
    hidden: int = 512
    pdrop: float = 0.1
    num_workers: int = 0
    seed: int = 1337
    val_split: float = 0.1
    model_out: str = "triple_validator.pt"
    log_dir: str = "runs/triple_validator"


def split_graphs(graphs: List[Dict], val_ratio: float, seed: int = 1337):
    rng = random.Random(seed)
    idxs = list(range(len(graphs)))
    rng.shuffle(idxs)
    n_val = max(1, int(len(idxs) * val_ratio))
    val_idx = set(idxs[:n_val])
    train_graphs, val_graphs = [], []
    for i, g in enumerate(graphs):
        (val_graphs if i in val_idx else train_graphs).append(g)
    return train_graphs, val_graphs


def train(cfg: TrainConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    writer = SummaryWriter(cfg.log_dir)
    
    corpus = GraphCorpus(cfg.data_glob)
    corpus.load()

    train_graphs, val_graphs = split_graphs(corpus.graphs, cfg.val_split, cfg.seed)
    print(f"Train graphs: {len(train_graphs)} | Val graphs: {len(val_graphs)}")

    train_ds = TripleDataset(train_graphs, neg_per_pos=cfg.neg_per_pos, seed=cfg.seed)
    val_ds   = TripleDataset(val_graphs,   neg_per_pos=cfg.neg_per_pos, seed=cfg.seed+1)

    encoder = build_text_encoder(prefer_qwen=True)
    emb_cache = EmbeddingCache(encoder)

    all_node_texts, all_rel_texts = corpus.all_texts()
    print(f"Unique node texts: {len(all_node_texts)} | relation texts: {len(all_rel_texts)}")
    
    print("Encoding texts...")
    emb_cache.encode_unique(all_node_texts + all_rel_texts)

    node_vecs: Dict[str, np.ndarray] = {}
    for g in train_graphs + val_graphs:
        for nd in g["nodes"].values():
            t = nd["text"]
            if t not in node_vecs:
                node_vecs[t] = emb_cache.get(t)

    train_ds = TripleDataset(train_graphs, neg_per_pos=cfg.neg_per_pos, seed=cfg.seed, text_to_vec=node_vecs)
    val_ds   = TripleDataset(val_graphs,   neg_per_pos=cfg.neg_per_pos, seed=cfg.seed+1, text_to_vec=node_vecs)

    sample_vec = emb_cache.get(all_node_texts[0]) if all_node_texts else emb_cache.get("__empty__")
    emb_dim = int(sample_vec.shape[0])
    print(f"Embedding dim = {emb_dim}")

    def _collate(batch):
        return collate_triples(batch, emb_cache, device)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, collate_fn=_collate)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, collate_fn=_collate)

    model = TripleValidator(dim=emb_dim, hidden=cfg.hidden, pdrop=cfg.pdrop).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    num_pos = sum(1 for ex in train_ds.examples if ex.label == 1)
    num_neg = len(train_ds) - num_pos
    ratio   = (num_neg / max(1, num_pos))
    pos_weight = torch.tensor([ratio], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"[info] pos_weight set to {ratio:.3f} (neg/pos)")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2, verbose=True
    )

    writer.add_graph(model, next(iter(train_loader))[0][:1])
    
    best_val_auc = -1.0
    best_state = None
    global_step = 0

    epoch_pbar = tqdm(range(1, cfg.epochs + 1), desc="Training", position=0)
    
    for epoch in epoch_pbar:
        model.train()
        total_loss = 0.0
        n_batches = 0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False, position=1)
        for feats, y in train_pbar:
            optimizer.zero_grad(set_to_none=True)
            logits = model(feats)
            if hasattr(cfg, 'loss') and cfg.loss == "pairwise":
                pos_idx = (y == 1).nonzero(as_tuple=False).squeeze(-1)
                neg_idx = (y == 0).nonzero(as_tuple=False).squeeze(-1)
                if len(pos_idx) == 0 or len(neg_idx) == 0:
                    continue
                k = int(min(len(pos_idx), len(neg_idx)))
                pos_sel = pos_idx[torch.randperm(len(pos_idx))[:k]]
                neg_sel = neg_idx[torch.randperm(len(neg_idx))[:k]]
                target = torch.ones(k, device=logits.device)
                margin = getattr(cfg, 'margin', 0.5)
                loss = F.margin_ranking_loss(logits[pos_sel], logits[neg_sel], target, margin=margin)
            else:
                loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += float(loss.item())
            n_batches += 1
            global_step += 1
            
            writer.add_scalar("Loss/Train_Batch", loss.item(), global_step)
            train_pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        avg_loss = total_loss / max(1, n_batches)
        writer.add_scalar("Loss/Train_Epoch", avg_loss, epoch)

        model.eval()
        val_logits_list, val_labels_list = [], []
        
        val_pbar = tqdm(val_loader, desc="Validation", leave=False, position=2)
        with torch.no_grad():
            for feats, y in val_pbar:
                logits = model(feats)
                probs_batch = torch.sigmoid(logits).cpu().numpy()
                val_logits_list.append(probs_batch)
                val_labels_list.append(y.cpu().numpy())
                
        if val_logits_list:
            val_logits = np.concatenate(val_logits_list)
            val_labels = np.concatenate(val_labels_list)
            probs = val_logits
            try:
                auc = roc_auc_score(val_labels, probs) if roc_auc_score else float('nan')
            except Exception:
                auc = float('nan')
            try:
                preds = (probs >= 0.5).astype(np.float32)
                acc = accuracy_score(val_labels, preds) if accuracy_score else float('nan')
            except Exception:
                acc = float('nan')
        else:
            auc, acc = float('nan'), float('nan')

        try:
            pr_auc = average_precision_score(val_labels, probs)
        except Exception:
            pr_auc = float('nan')

        neg_ratio = float((val_labels == 0).mean())
        writer.add_scalar("Metrics/Val_AUC", auc, epoch)
        writer.add_scalar("Metrics/Val_PR_AUC", pr_auc, epoch)
        writer.add_scalar("Metrics/Val_Accuracy", acc, epoch)
        writer.add_scalar("Baselines/AlwaysNegative_Accuracy", neg_ratio, epoch)
        
        neg_ratio = float((val_labels == 0).mean()) if val_logits_list else float('nan')
        epoch_pbar.set_postfix({
            "train_loss": f"{avg_loss:.4f}",
            "val_auc": f"{auc:.4f}",
            "pr_auc": f"{pr_auc:.4f}",
            "val_acc": f"{acc:.4f}",
            "base_acc": f"{neg_ratio:.4f}",
        })
        scheduler.step(auc if auc == auc else 0.0)
        
        if auc == auc and auc > best_val_auc:
            best_val_auc = auc
            best_state = {
                "model_state": model.state_dict(),
                "emb_dim": emb_dim,
                "cfg": cfg.__dict__,
            }
            writer.add_scalar("Metrics/Best_Val_AUC", best_val_auc, epoch)

    writer.close()
    
    if best_state is not None:
        torch.save(best_state, cfg.model_out)
        print(f"Saved best model to {cfg.model_out} (val_auc={best_val_auc:.4f}).")
    else:
        print("Training finished but no validation batches were available to select best model.")


@torch.no_grad()
def score_triple(model_path: str, u_text: str, r_text: str, v_text: str) -> float:
    state = torch.load(model_path, map_location="cpu")
    emb_dim = state["emb_dim"]

    encoder = build_text_encoder(prefer_qwen=True)
    emb_cache = EmbeddingCache(encoder)
    emb_cache.encode_unique([u_text, r_text, v_text])

    u = torch.from_numpy(emb_cache.get(u_text)).unsqueeze(0)
    r = torch.from_numpy(emb_cache.get(r_text)).unsqueeze(0)
    v = torch.from_numpy(emb_cache.get(v_text)).unsqueeze(0)

    absdiff = torch.abs(u - v)
    hadamard = u * v
    feats = torch.cat([u, v, r, absdiff, hadamard], dim=1).float()

    model = TripleValidator(dim=emb_dim)
    model.load_state_dict(state["model_state"]) 
    model.eval()

    logit = model(feats).item()
    prob = 1.0 / (1.0 + np.exp(-logit))
    return float(prob)


if __name__ == "__main__":
    cfg = TrainConfig(
        data_glob=r"F:\LLMGraph\graphs\*.gexf",
        batch_size=256,
        epochs=40,
        lr=1e-3,
        weight_decay=1e-4,
        neg_per_pos=8,
        hidden=512,
        pdrop=0.1,
        num_workers=0,
        seed=1337,
        val_split=0.1,
        model_out="triple_validator.pt",
        log_dir="runs/triple_validator"
    )
    train(cfg)
