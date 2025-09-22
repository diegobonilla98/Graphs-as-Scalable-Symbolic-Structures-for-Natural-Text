import json
from typing import Dict, Any, Iterable, Tuple
import networkx as nx
import pandas as pd

def _flatten(d: Dict[str, Any], parent: str = "") -> Dict[str, Any]:
    out = {}
    for k, v in (d or {}).items():
        key = f"{parent}.{k}" if parent else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out

def _scalar(x: Any) -> Any:
    if x is None or x == "": return ""
    if isinstance(x, (str, int, float, bool)): return x
    try: return json.dumps(x, ensure_ascii=False)
    except Exception: return str(x)

def _validate(data: Dict[str, Any]) -> Tuple[list, list, bool]:
    if not isinstance(data, dict) or "graph" not in data:
        raise ValueError("missing 'graph'")
    g = data["graph"]
    directed = bool(g.get("directed", True))
    nodes, edges = g.get("nodes", []), g.get("edges", [])
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("'nodes' and 'edges' must be lists")
    ids = [n.get("id") for n in nodes]
    if any(i is None for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("node ids must be unique and non-null")
    idset = set(ids)
    for e in edges:
        if "source" not in e or "target" not in e:
            raise ValueError("each edge needs 'source' and 'target'")
        if e["source"] not in idset or e["target"] not in idset:
            raise ValueError(f"edge references unknown node: {e}")
    return nodes, edges, directed

def _needs_multi(edges: Iterable[Dict[str, Any]]) -> bool:
    seen = set()
    for e in edges:
        key = (e["source"], e["target"])
        if key in seen: return True
        seen.add(key)
    return False

def llm_json_to_gephi_files(s: str, out_base: str = "graph") -> Dict[str, str]:
    data = json.loads(s)
    nodes, edges, directed = _validate(data)

    G = nx.MultiDiGraph() if directed else nx.MultiGraph()
    if not _needs_multi(edges):
        G = nx.DiGraph() if directed else nx.Graph()

    # nodes
    for n in nodes:
        nid = n["id"]
        label = n.get("label") or n.get("text") or nid
        attrs = {"type": _scalar(n.get("type", "")), "label": _scalar(label)}
        attrs.update({k: _scalar(v) for k, v in _flatten(n.get("attrs", {})).items()})
        G.add_node(nid, **attrs)

    # edges
    edge_rows = []
    edge_cols = {"relation", "label"}  # guaranteed columns
    for idx, e in enumerate(edges):
        rel = e.get("relation")
        if not rel:  # fallback for older schema
            rel = e.get("type", "")
        attrs = {"relation": _scalar(rel), "label": _scalar(rel)}
        attrs.update({k: _scalar(v) for k, v in _flatten(e.get("attrs", {})).items()})
        edge_cols.update(attrs.keys())

        if isinstance(G, (nx.MultiDiGraph, nx.MultiGraph)):
            G.add_edge(e["source"], e["target"], key=idx, **attrs)
        else:
            G.add_edge(e["source"], e["target"], **attrs)

        row = {"source": e["source"], "target": e["target"], **attrs}
        edge_rows.append(row)

    # write GEXF
    gexf = f"{out_base}.gexf"
    nx.write_gexf(G, gexf)

    # write CSVs
    node_rows, node_cols = [], {"id", "label", "type"}
    for nid, a in G.nodes(data=True):
        row = {"id": nid, "label": a.get("label", ""), "type": a.get("type", "")}
        for k, v in a.items():
            if k not in ("label", "type"):
                node_cols.add(k); row[k] = v
        node_rows.append(row)

    def _norm(rows, cols):
        cols = list(cols)
        for r in rows:
            for c in cols:
                if c not in r: r[c] = ""
        return cols, rows

    node_cols = ["id", "label", "type"] + sorted(c for c in node_cols if c not in ("id", "label", "type"))
    edge_cols = ["source", "target"] + sorted(edge_cols)

    node_cols, node_rows = _norm(node_rows, node_cols)
    edge_cols, edge_rows = _norm(edge_rows, edge_cols)

    nodes_csv = f"{out_base}-nodes.csv"
    edges_csv = f"{out_base}-edges.csv"
    pd.DataFrame(node_rows, columns=node_cols).to_csv(nodes_csv, index=False)
    pd.DataFrame(edge_rows, columns=edge_cols).to_csv(edges_csv, index=False)

    return {"gexf": gexf, "nodes_csv": nodes_csv, "edges_csv": edges_csv}
