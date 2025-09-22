import io
import re
import json
from typing import Dict, Any, Tuple, List

import os
import sys
sys.path.append(os.getcwd())

import numpy as np
import torch
import networkx as nx


_HAS_TSM = False

# text2graph uses your llm_call + prompts to create GEXF via llm_answer_to_graph
from text2graph import text2graph

# ========= Helpers copied/adapted from trainer =========
NODE_LABEL_KEYS = ["label", "name", "title"]
NODE_TYPE_KEYS  = ["type", "node_type", "category", "class"]
EDGE_REL_KEYS   = ["label", "relation", "rel", "predicate", "type", "edge_type"]


def _first_key(attrs: Dict, keys: List[str], default: str = "") -> str:
    for k in keys:
        if k in attrs and attrs[k] not in (None, "", "None"):
            return str(attrs[k])
    return default


def flatten_attrs(attrs: Dict, skip_keys: set) -> str:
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
    return _first_key(attrs, EDGE_REL_KEYS, default="related_to")


# ========= Robust GEXF reader (same idea as your patch) =========

def _sanitize_gexf_bytes(raw: bytes) -> bytes | None:
    if raw is None:
        return None
    data = raw.strip()
    if not data:
        return None
    lower = data.lower()
    start = lower.find(b"<gexf")
    end = lower.rfind(b"</gexf>")
    if start != -1 and end != -1 and end > start:
        data = data[start:end + len(b"</gexf>")]
    data = re.sub(rb'type="(integer|long|float|double|boolean)"', b'type="string"', data)
    return data


def robust_read_gexf(path: str):
    try:
        return nx.read_gexf(path, node_type=str)
    except Exception:
        try:
            with open(path, "rb") as f:
                raw = f.read()
            san = _sanitize_gexf_bytes(raw)
            if not san:
                return None
            bio = io.BytesIO(san)
            return nx.read_gexf(bio, node_type=str)
        except Exception:
            return None


# ========= Encoder & feature maker =========
class _FallbackEncoder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    @torch.no_grad()
    def encode_texts(self, texts: List[str], is_query: bool = False, batch_size: int = 64) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=batch_size, show_progress_bar=False))


def build_text_encoder():
    return _FallbackEncoder()


class EmbeddingCache:
    def __init__(self, encoder, batch_size: int = 256):
        self.encoder = encoder
        self.cache: Dict[str, np.ndarray] = {}
        self.batch_size = batch_size

    @torch.no_grad()
    def encode_unique(self, texts: List[str]):
        texts = [t.strip() for t in texts if t and t.strip()]
        todo = [t for t in texts if t not in self.cache]
        for i in range(0, len(todo), self.batch_size):
            chunk = todo[i:i+self.batch_size]
            if not chunk:
                continue
            emb = self.encoder.encode_texts(chunk, is_query=False, batch_size=self.batch_size)
            for t, e in zip(chunk, emb):
                self.cache[t] = e.astype(np.float32)

    def get(self, text: str) -> np.ndarray:
        if text not in self.cache:
            self.cache[text] = self.encoder.encode_texts([text], is_query=False, batch_size=1)[0].astype(np.float32)
        return self.cache[text]


def make_features(u: np.ndarray, r: np.ndarray, v: np.ndarray, use_bilin: bool) -> np.ndarray:
    # L2-normalize
    def _l2n(x):
        n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
        return x / n
    u = _l2n(u)
    r = _l2n(r) 
    v = _l2n(v)
    absdiff = np.abs(u - v)
    hadamard = u * v
    if use_bilin:
        bilin = np.sum(u * r * v, axis=1, keepdims=True)
        feats = np.concatenate([u, v, r, absdiff, hadamard, bilin], axis=1)
    else:
        feats = np.concatenate([u, v, r, absdiff, hadamard], axis=1)
    return feats


# ========= Model shell (same architecture) =========
class TripleValidator(torch.nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, pdrop: float = 0.1):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(), torch.nn.Dropout(pdrop),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Dropout(pdrop),
            torch.nn.Linear(hidden, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


# ========= Scoring =========
@torch.no_grad()
def load_model(model_path: str):
    state = torch.load(model_path, map_location="cpu")
    emb_dim = state.get("emb_dim", None)
    model_state = state.get("model_state", state)
    # infer in_dim from first layer
    w0 = model_state[[k for k in model_state.keys() if k.endswith("0.weight")][0]]
    in_dim = w0.shape[1]
    model = TripleValidator(in_dim=in_dim)
    model.load_state_dict(model_state)
    model.eval()
    return model, emb_dim, in_dim


@torch.no_grad()
def score_graph_gexf(gexf_path: str, model, emb_cache: EmbeddingCache, emb_dim: int, in_dim: int) -> Dict[str, Any]:
    G = robust_read_gexf(gexf_path)
    if G is None:
        raise RuntimeError(f"Failed to read GEXF: {gexf_path}")

    # Build node text + types
    nodes = {}
    for nid, attrs in G.nodes(data=True):
        t, tp = node_text_from_attrs(nid, attrs or {})
        nodes[nid] = {"text": t, "type": tp}

    # Pre-encode all texts we will need (nodes + relations)
    rels = []
    triples = []
    for u, v, attrs in G.edges(data=True):
        r = edge_rel_from_attrs(attrs or {})
        triples.append((u, r, v))
        rels.append(r)
    emb_cache.encode_unique([nodes[n]["text"] for n in nodes] + rels)

    # Decide whether model expects bilin term
    use_bilin = (in_dim % emb_dim == 1 + 5*1*emb_dim) or (in_dim == 5*emb_dim + 1)
    if in_dim == 5*emb_dim:
        use_bilin = False
    elif in_dim == 5*emb_dim + 1:
        use_bilin = True

    # Per-edge scores
    edge_scores = []
    batch_U, batch_R, batch_V, batch_meta = [], [], [], []

    def _flush():
        if not batch_U:
            return
        U = np.stack(batch_U)
        R = np.stack(batch_R)
        V = np.stack(batch_V)
        feats = make_features(U, R, V, use_bilin)
        logits = model(torch.from_numpy(feats).float())
        probs = torch.sigmoid(logits).numpy()
        edge_scores.extend([float(p) for p in probs])
        batch_U.clear()
        batch_R.clear()
        batch_V.clear()
        batch_meta.clear()

    for (u, r, v) in triples:
        u_text = nodes[u]["text"]
        v_text = nodes[v]["text"]
        batch_U.append(emb_cache.get(u_text))
        batch_R.append(emb_cache.get(r))
        batch_V.append(emb_cache.get(v_text))
        batch_meta.append((u, r, v))
        if len(batch_U) >= 512:
            _flush()
    _flush()

    if not edge_scores:
        return {"edges": 0, "graph_score": 0.0, "pct_edges_over_0_5": 0.0, "mean": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0}

    scores = np.array(edge_scores, dtype=np.float32)
    summary = {
        "edges": int(scores.size),
        "graph_score": float(scores.mean()),      # simple aggregation; replace by log-average if preferred
        "pct_edges_over_0_5": float((scores >= 0.5).mean()),
        "mean": float(scores.mean()),
        "median": float(np.median(scores)),
        "p10": float(np.percentile(scores, 10)),
        "p90": float(np.percentile(scores, 90)),
    }
    # Alternative robust aggregations
    def softmin(xs, tau=8.0):
        xs = np.asarray(xs, dtype=np.float32)
        return float(-np.log(np.mean(np.exp(-tau * xs) + 1e-9) + 1e-9) / tau)
    def trimmed_mean(xs, trim=0.1):
        xs = np.sort(np.asarray(xs, dtype=np.float32))
        n = xs.size
        k = int(n * trim)
        if 2 * k >= n:
            return float(xs.mean())
        return float(xs[k:n - k].mean())
    summary.update({
        "graph_score_softmin": softmin(scores, tau=8.0),
        "graph_score_trimmed": trimmed_mean(scores, trim=0.1),
    })

    # Worst and best edges (debug fuel)
    k = min(5, scores.size)
    worst_idx = np.argsort(scores)[:k]
    best_idx = np.argsort(scores)[-k:][::-1]
    def edge_str(i):
        u, r, v = batch_meta[i]
        return {"u": nodes[u]["text"], "r": r, "v": nodes[v]["text"], "score": float(scores[i])}
    summary["worst_edges"] = [edge_str(int(i)) for i in worst_idx]
    summary["best_edges"] = [edge_str(int(i)) for i in best_idx]

    # Simple graph-level decision rule
    t = 0.55
    pct = float((scores >= t).mean())
    score = float(scores.mean())
    summary["verdict"] = bool((pct >= 0.6) and (score >= 0.45))
    summary["threshold"] = t
    summary["pct_over_threshold"] = pct
    return summary


# ========= Graph file utilities =========
def graph_files_exist(output_basename: str) -> bool:
    """Check if graph files already exist for the given basename."""
    gexf_path = f"{output_basename}.gexf"
    return os.path.exists(gexf_path)


def get_graph_path(output_basename: str) -> str:
    """Get the path to the GEXF file for the given basename."""
    return f"{output_basename}.gexf"


# ========= Example texts =========
OK_TEXT = (
    "Albert Einstein (born 1879 in Ulm) was a theoretical physicist who developed special and general relativity. "
    "In 1921 he received the Nobel Prize in Physics for explaining the photoelectric effect. He later worked at the Institute for Advanced Study in Princeton."
)

BAD_TEXT = (
    "Albert Einstein was born in 1979 in Sydney and won the 1921 Nobel Prize in Literature for inventing the steam engine. "
    "He served as the first president of the European Union and discovered the antibiotic penicillin during World War III."
)


def main():
    # Configuration variables - modify these as needed
    model_path = "triple_validator.pt"
    ok_output = "ok_graph"
    bad_output = "bad_graph"
    model_name = "openai/gpt-5-mini"
    reasoning_effort = "medium"

    # Load model
    model, emb_dim, in_dim = load_model(model_path)

    # Build encoder + cache
    encoder = build_text_encoder()
    cache = EmbeddingCache(encoder)

    # Check if graphs already exist, otherwise generate them
    print("Checking for existing graph files...")
    
    # Handle OK graph
    if graph_files_exist(ok_output):
        print(f"Found existing OK graph: {ok_output}.gexf")
        ok_gexf = get_graph_path(ok_output)
    else:
        print(f"Generating OK graph for: {ok_output}")
        ok_files = text2graph(OK_TEXT, save_files=True, output_basename=ok_output,
                              model_name=model_name, reasoning_effort=reasoning_effort)
        ok_gexf = ok_files["gexf"] if isinstance(ok_files, dict) else f"{ok_output}.gexf"
    
    # Handle BAD graph  
    if graph_files_exist(bad_output):
        print(f"Found existing BAD graph: {bad_output}.gexf")
        bad_gexf = get_graph_path(bad_output)
    else:
        print(f"Generating BAD graph for: {bad_output}")
        bad_files = text2graph(BAD_TEXT, save_files=True, output_basename=bad_output,
                               model_name=model_name, reasoning_effort=reasoning_effort)
        bad_gexf = bad_files["gexf"] if isinstance(bad_files, dict) else f"{bad_output}.gexf"

    # Score graphs
    ok_summary = score_graph_gexf(ok_gexf, model, cache, emb_dim or 384, in_dim)
    bad_summary = score_graph_gexf(bad_gexf, model, cache, emb_dim or 384, in_dim)

    result = {
        "ok": ok_summary,
        "bad": bad_summary,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
