import os
from collections import Counter
from statistics import mean
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for PDF generation
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import networkx as nx
import pandas as pd


# ------------------------- helpers -------------------------

def load_and_simplify(path: str) -> Tuple[nx.Graph, nx.Graph, bool]:
    """
    Load a GEXF graph. Collapse parallel edges by summing 'weight'.
    Return (G_simple, G_undirected, directed_flag).
    """
    G_raw = nx.read_gexf(path)
    directed = G_raw.is_directed()

    # Collapse to simple graph (sum weights across parallel edges)
    if directed:
        H = nx.DiGraph()
    else:
        H = nx.Graph()

    for u, v, data in G_raw.edges(data=True):
        w = data.get("weight", 1.0)
        if H.has_edge(u, v):
            H[u][v]["weight"] += float(w)
        else:
            H.add_edge(u, v, **{**data, "weight": float(w)})

    # Preserve node attrs
    for n, attrs in G_raw.nodes(data=True):
        H.nodes[n].update(attrs)

    # Undirected projection for some measures
    U = H.to_undirected()

    return H, U, directed


def safe_number(x, ndigits=6):
    try:
        return round(float(x), ndigits)
    except Exception:
        return None


def largest_component(G: nx.Graph) -> nx.Graph:
    if len(G) == 0:
        return G
    if G.is_directed():
        comps = list(nx.weakly_connected_components(G))
        nodes = max(comps, key=len)
        return G.subgraph(nodes).copy()
    else:
        comps = list(nx.connected_components(G))
        nodes = max(comps, key=len)
        return G.subgraph(nodes).copy()


def compute_basic_stats(G: nx.Graph, U: nx.Graph, directed: bool, max_exact_apl: int) -> Dict:
    n = G.number_of_nodes()
    m = G.number_of_edges()
    stats = {
        "nodes": n,
        "edges": m,
        "directed": bool(directed),
        "density": safe_number(nx.density(G)),
        "avg_degree": safe_number(2*m/n if n else 0),
    }

    # components
    if directed:
        wcc = list(nx.weakly_connected_components(G))
        scc = list(nx.strongly_connected_components(G))
        stats["weak_components"] = len(wcc)
        stats["strong_components"] = len(scc)
        stats["giant_weak_component_size"] = max((len(c) for c in wcc), default=0)
    else:
        cc = list(nx.connected_components(G))
        stats["components"] = len(cc)
        stats["giant_component_size"] = max((len(c) for c in cc), default=0)

    # reciprocity (directed only)
    if directed:
        try:
            stats["reciprocity"] = safe_number(nx.reciprocity(G))
        except Exception:
            stats["reciprocity"] = None

    # clustering (use undirected projection)
    try:
        stats["avg_clustering"] = safe_number(nx.average_clustering(U, weight="weight"))
        stats["transitivity"] = safe_number(nx.transitivity(U))
    except Exception:
        stats["avg_clustering"] = None
        stats["transitivity"] = None

    # path metrics on the giant component (undirected view)
    GC = largest_component(U)
    stats["largest_component_nodes"] = GC.number_of_nodes()
    stats["largest_component_edges"] = GC.number_of_edges()

    if GC.number_of_nodes() > 1:
        if GC.number_of_nodes() <= max_exact_apl:
            try:
                stats["avg_path_length"] = safe_number(nx.average_shortest_path_length(GC, weight=None))
                stats["diameter"] = int(nx.diameter(GC))
            except Exception:
                stats["avg_path_length"] = None
                stats["diameter"] = None
        else:
            # fast double-sweep approximation
            v0 = next(iter(GC.nodes()))
            ecc1 = nx.single_source_shortest_path_length(GC, v0)
            v1 = max(ecc1, key=ecc1.get)
            ecc2 = nx.single_source_shortest_path_length(GC, v1)
            # second farthest node not directly used; we only need the diameter approximation
            _ = max(ecc2, key=ecc2.get)
            approx_diam = max(ecc2.values())
            stats["diameter_approx"] = int(approx_diam)
            # sample APL (uniform 1024 pairs or 1% of nodes, whichever bigger)
            sample = max(1024, GC.number_of_nodes() // 100)
            import random
            nodes = list(GC.nodes())
            dists = []
            for _ in range(sample):
                a, b = random.sample(nodes, 2)
                try:
                    d = nx.shortest_path_length(GC, a, b)
                    dists.append(d)
                except nx.NetworkXNoPath:
                    pass
            stats["avg_path_length_approx"] = safe_number(mean(dists) if dists else None)

    return stats


def compute_distributions(G: nx.Graph) -> Dict[pd.DataFrame, pd.DataFrame]:
    # node type distribution (if present)
    type_counts = Counter(G.nodes[n].get("type", "") for n in G.nodes())
    type_df = pd.DataFrame([{"type": t or "(missing)", "count": c} for t, c in type_counts.items()]) \
                .sort_values("count", ascending=False)

    # edge relation distribution (if present)
    rel_counts = Counter(G.edges[u, v].get("relation", "") for u, v in G.edges())
    rel_df = pd.DataFrame([{"relation": r or "(missing)", "count": c} for r, c in rel_counts.items()]) \
                .sort_values("count", ascending=False)

    return type_df, rel_df


def compute_centralities(G: nx.Graph, directed: bool, bet_k: int) -> pd.DataFrame:
    """
    Degree, in/out degree (if directed), betweenness (approx by k samples),
    closeness, PageRank, HITS (directed only), eigenvector (undirected projection).
    """
    nodes = list(G.nodes())
    idx = pd.Index(nodes, name="id")

    # degree variants
    deg = dict(G.degree())
    df = pd.DataFrame(index=idx)
    df["degree"] = pd.Series(deg)

    if directed:
        df["in_degree"] = pd.Series(dict(G.in_degree()))
        df["out_degree"] = pd.Series(dict(G.out_degree()))

    # betweenness (approx)
    try:
        bet = nx.betweenness_centrality(G, k=min(bet_k, len(nodes)), seed=42, normalized=True)
        df["betweenness"] = pd.Series(bet)
    except Exception:
        df["betweenness"] = None

    # closeness
    try:
        clo = nx.closeness_centrality(G)
        df["closeness"] = pd.Series(clo)
    except Exception:
        df["closeness"] = None

    # PageRank (directed uses direction; undirected uses symmetric)
    try:
        pr = nx.pagerank(G, weight="weight")
        df["pagerank"] = pd.Series(pr)
    except Exception:
        df["pagerank"] = None

    # HITS (directed only)
    if directed:
        try:
            hubs, auth = nx.hits(G, max_iter=200, normalized=True)
            df["hits_hub"] = pd.Series(hubs)
            df["hits_auth"] = pd.Series(auth)
        except Exception:
            df["hits_hub"] = None
            df["hits_auth"] = None

    # eigenvector centrality on undirected projection
    try:
        ev = nx.eigenvector_centrality(G.to_undirected(), max_iter=500)
        df["eigenvector"] = pd.Series(ev)
    except Exception:
        df["eigenvector"] = None

    # k-core number (on undirected view)
    try:
        core = nx.core_number(G.to_undirected())
        df["k_core"] = pd.Series(core)
    except Exception:
        df["k_core"] = None

    return df.reset_index()


def compute_components(G: nx.Graph) -> pd.DataFrame:
    rows = []
    if G.is_directed():
        weak = list(nx.weakly_connected_components(G))
        strong = list(nx.strongly_connected_components(G))
        weak_id = {}
        for i, comp in enumerate(weak):
            for n in comp:
                weak_id[n] = i
        strong_id = {}
        for i, comp in enumerate(strong):
            for n in comp:
                strong_id[n] = i
        for n in G.nodes():
            rows.append({"id": n, "weak_component": weak_id.get(n, -1), "strong_component": strong_id.get(n, -1)})
    else:
        comps = list(nx.connected_components(G))
        comp_id = {}
        for i, comp in enumerate(comps):
            for n in comp:
                comp_id[n] = i
        for n in G.nodes():
            rows.append({"id": n, "component": comp_id.get(n, -1)})
    return pd.DataFrame(rows)


def compute_communities(U: nx.Graph) -> Tuple[pd.DataFrame, Dict]:
    """
    Community detection on undirected projection using greedy modularity.
    Returns (membership dataframe, summary dict with modularity & counts).
    """
    if U.number_of_nodes() == 0:
        return pd.DataFrame(columns=["id", "community"]), {"communities": 0, "modularity": None, "sizes": []}

    # Greedy modularity communities (deterministic, no extra deps)
    comms = list(nx.algorithms.community.greedy_modularity_communities(U, weight="weight"))
    membership = {}
    for cid, nodes in enumerate(comms):
        for n in nodes:
            membership[n] = cid

    # modularity
    try:
        Q = nx.algorithms.community.quality.modularity(U, comms, weight="weight")
    except Exception:
        Q = None

    df = pd.DataFrame({"id": list(membership.keys()), "community": list(membership.values())})
    summary = {"communities": len(comms), "modularity": safe_number(Q), "sizes": sorted((len(c) for c in comms), reverse=True)}
    return df, summary


def compute_assortativity(U: nx.Graph) -> Dict:
    out = {}
    # Attribute assortativity on 'type' if present on most nodes
    types = [U.nodes[n].get("type") for n in U.nodes()]
    coverage = sum(1 for t in types if t is not None) / max(1, len(types))
    if coverage > 0.5:
        try:
            r = nx.attribute_assortativity_coefficient(U, attribute="type")
            out["type_assortativity"] = safe_number(r)
        except Exception:
            out["type_assortativity"] = None
    else:
        out["type_assortativity"] = None
    # Degree assortativity
    try:
        out["degree_assortativity"] = safe_number(nx.degree_assortativity_coefficient(U, x="out", y="in")) \
                                      if U.is_directed() else safe_number(nx.degree_assortativity_coefficient(U))
    except Exception:
        out["degree_assortativity"] = None
    return out


def directed_triads(G: nx.DiGraph, triads_max_n: int) -> Dict[str, int]:
    if not G.is_directed():
        return {}
    if G.number_of_nodes() > triads_max_n:
        return {}
    try:
        from networkx.algorithms.triads import triadic_census
        return triadic_census(G)
    except Exception:
        return {}


# ------------------------- PDF report generation -------------------------

def _format_number(value, default_str="-") -> str:
    try:
        if value is None:
            return default_str
        if isinstance(value, int):
            return f"{value:,}"
        return f"{float(value):,.4g}"
    except Exception:
        return default_str


def _topk(df: pd.DataFrame, col: str, k: int = 10):
    if col in df.columns:
        return (
            df[["id", col]]
            .dropna()
            .sort_values(col, ascending=False)
            .head(k)
            .values
            .tolist()
        )
    return []


def _figsize_portrait():
    return (8.27, 11.69)


def _figsize_landscape():
    return (11.69, 8.27)


def _draw_summary_page(pdf: PdfPages, input_path: str, summary: Dict, cent_df: pd.DataFrame):
    fig = plt.figure(figsize=_figsize_portrait())
    fig.suptitle("Graph Report", fontsize=20, y=0.98)

    ax_title = fig.add_axes([0.08, 0.93, 0.84, 0.04])
    ax_title.axis("off")
    ax_title.text(0, 0.5, f"Source: {os.path.basename(input_path)}", fontsize=10, va="center")

    ax_left = fig.add_axes([0.07, 0.55, 0.86, 0.32])
    ax_left.axis("off")

    lines = []
    directed_str = "Directed" if summary.get("directed") else "Undirected"
    if summary.get("directed"):
        components_text = (
            f"Weak components: {_format_number(summary.get('weak_components'))} | "
            f"Strong components: {_format_number(summary.get('strong_components'))} | "
            f"Giant weak comp size: {_format_number(summary.get('giant_weak_component_size'))}"
        )
    else:
        components_text = (
            f"Components: {_format_number(summary.get('components'))} | "
            f"Giant comp size: {_format_number(summary.get('giant_component_size'))}"
        )

    lines.append(f"Nodes: {_format_number(summary.get('nodes'))}    Edges: {_format_number(summary.get('edges'))}    {directed_str}")
    lines.append(f"Density: {_format_number(summary.get('density'))}    Avg degree: {_format_number(summary.get('avg_degree'))}")
    if summary.get("directed"):
        lines.append(f"Reciprocity: {_format_number(summary.get('reciprocity'))}")
    lines.append(f"Avg clustering: {_format_number(summary.get('avg_clustering'))}    Transitivity: {_format_number(summary.get('transitivity'))}")
    if "avg_path_length" in summary:
        lines.append(f"Avg shortest path length: {_format_number(summary.get('avg_path_length'))}    Diameter: {_format_number(summary.get('diameter'))}")
    else:
        lines.append(f"Avg path length (approx): {_format_number(summary.get('avg_path_length_approx'))}    Diameter (approx): {_format_number(summary.get('diameter_approx'))}")
    lines.append(components_text)

    comm = summary.get("communities", {})
    if isinstance(comm, dict):
        lines.append(
            f"Communities: {_format_number(comm.get('communities'))}    Modularity: {_format_number(comm.get('modularity'))}"
        )

    if "type_assortativity" in summary or "degree_assortativity" in summary:
        lines.append(
            f"Assortativity (type): {_format_number(summary.get('type_assortativity'))}    "
            f"Assortativity (degree): {_format_number(summary.get('degree_assortativity'))}"
        )

    ax_left.text(0.01, 1.0, "Overview", fontsize=14, fontweight="bold", va="top")
    for i, ln in enumerate(lines):
        ax_left.text(0.02, 0.88 - i * 0.08, ln, fontsize=11, va="top")

    ax_cols = [
        fig.add_axes([0.07, 0.08, 0.26, 0.38]),
        fig.add_axes([0.37, 0.08, 0.26, 0.38]),
        fig.add_axes([0.67, 0.08, 0.26, 0.38]),
    ]
    titles = ["Top PageRank", "Top Betweenness", "Top Eigenvector"]
    cols = ["pagerank", "betweenness", "eigenvector"]
    for ax, title, col in zip(ax_cols, titles, cols):
        ax.axis("off")
        ax.set_title(title, fontsize=12)
        rows = _topk(cent_df, col, k=12)
        if not rows:
            ax.text(0.0, 0.9, "N/A", fontsize=10)
            continue
        y = 0.9
        ax.text(0.0, y, "Rank", fontsize=10, fontweight="bold")
        ax.text(0.2, y, "Node", fontsize=10, fontweight="bold")
        ax.text(0.8, y, col, fontsize=10, fontweight="bold", ha="right")
        y -= 0.06
        for i, (node, score) in enumerate(rows, start=1):
            node_str = str(node)
            if len(node_str) > 18:
                node_str = node_str[:15] + "…"
            ax.text(0.0, y, f"{i}", fontsize=9)
            ax.text(0.2, y, node_str, fontsize=9)
            ax.text(0.8, y, _format_number(score), fontsize=9, ha="right")
            y -= 0.055

    pdf.savefig(fig)
    plt.close(fig)

def _draw_graph_overview_page(pdf: PdfPages, G: nx.Graph, U: nx.Graph, comm_df: pd.DataFrame):
    GC = largest_component(U)
    fig = plt.figure(figsize=_figsize_landscape())
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_title("Graph Visualization (Largest Component)", fontsize=14)
    ax.axis("off")

    num_nodes = GC.number_of_nodes()
    max_nodes_to_draw = 1200
    H = GC
    if num_nodes > max_nodes_to_draw:
        degrees = dict(GC.degree())
        top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:max_nodes_to_draw]
        H = GC.subgraph(top_nodes)

    community_map = {}
    if comm_df is not None and not comm_df.empty and "id" in comm_df.columns and "community" in comm_df.columns:
        community_map = dict(zip(comm_df["id"], comm_df["community"]))
    communities = [community_map.get(n, -1) for n in H.nodes()]
    uniq_comms = sorted(set(communities))
    if len(uniq_comms) <= 1:
        colors = ["#1f77b4"] * len(communities)
    else:
        import matplotlib.cm as cm
        cmap = cm.tab20
        comm_to_color = {c: cmap(i / len(uniq_comms)) for i, c in enumerate(uniq_comms)}
        colors = [comm_to_color[c] for c in communities]

    pos = nx.spring_layout(H, seed=42, weight="weight")
    node_sizes = np.array([H.degree(n) for n in H.nodes()], dtype=float)
    if node_sizes.size == 0:
        node_sizes = np.array([10.0])
    s_min, s_max = max(node_sizes.min(), 1.0), node_sizes.max()
    scaled = 100 + 800 * (node_sizes - s_min) / max(1.0, (s_max - s_min))

    nx.draw_networkx_edges(H, pos, ax=ax, width=0.3, alpha=0.25)
    nx.draw_networkx_nodes(H, pos, ax=ax, node_size=scaled, node_color=colors, linewidths=0.2, edgecolors="#333333")
    if H.number_of_nodes() <= 200:
        labels = {n: str(n) for n in H.nodes()}
        nx.draw_networkx_labels(H, pos, labels=labels, ax=ax, font_size=7)
    else:
        degrees = dict(H.degree())
        top_label_nodes = sorted(degrees, key=degrees.get, reverse=True)[:30]
        labels = {n: str(n) for n in top_label_nodes}
        nx.draw_networkx_labels(H, pos, labels=labels, ax=ax, font_size=7)

    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def _draw_degree_distribution_page(pdf: PdfPages, G: nx.Graph):
    fig = plt.figure(figsize=_figsize_landscape())
    ax = fig.add_subplot(111)
    ax.set_title("Degree Distribution (log-log)")
    degrees = np.array([d for _, d in G.degree()], dtype=float)
    if degrees.size == 0:
        degrees = np.array([0.0])
    ax.hist(degrees, bins=50, color="#1f77b4", alpha=0.85)
    ax.set_xlabel("Degree")
    ax.set_ylabel("Count")
    ax.set_yscale("log")
    ax.set_xscale("log")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _draw_centrality_bars_page(pdf: PdfPages, cent_df: pd.DataFrame):
    measures = [
        ("pagerank", "Top PageRank"),
        ("betweenness", "Top Betweenness"),
        ("eigenvector", "Top Eigenvector"),
    ]
    available = [(c, t) for c, t in measures if c in cent_df.columns and cent_df[c].notna().any()]
    if not available:
        return
    fig = plt.figure(figsize=_figsize_landscape())
    axes = [fig.add_subplot(1, len(available), i + 1) for i in range(len(available))]
    for ax, (col, title) in zip(axes, available):
        top = cent_df[["id", col]].dropna().sort_values(col, ascending=False).head(20)
        ax.barh(top["id"].astype(str), top[col], color="#2ca02c")
        ax.set_title(title)
        ax.invert_yaxis()
        ax.set_xlabel(col)
        ax.set_ylabel("Node")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _draw_distributions_page(pdf: PdfPages, type_df: pd.DataFrame, rel_df: pd.DataFrame):
    fig = plt.figure(figsize=_figsize_landscape())
    axes = [fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)]

    axes[0].set_title("Node Type Distribution (top 20)")
    tdf = type_df.head(20)
    if not tdf.empty:
        axes[0].barh(tdf["type"].astype(str), tdf["count"], color="#ff7f0e")
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Count")
    else:
        axes[0].text(0.5, 0.5, "No 'type' attribute", ha="center")
        axes[0].set_xticks([])
        axes[0].set_yticks([])

    axes[1].set_title("Edge Relation Distribution (top 20)")
    rdf = rel_df.head(20)
    if not rdf.empty:
        axes[1].barh(rdf["relation"].astype(str), rdf["count"], color="#17becf")
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Count")
    else:
        axes[1].text(0.5, 0.5, "No 'relation' attribute", ha="center")
        axes[1].set_xticks([])
        axes[1].set_yticks([])

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _draw_components_communities_page(pdf: PdfPages, G: nx.Graph, summary: Dict):
    fig = plt.figure(figsize=_figsize_landscape())
    axes = [fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)]

    axes[0].set_title("Component Sizes (top 20)")
    sizes = []
    if G.is_directed():
        for comp in nx.weakly_connected_components(G):
            sizes.append(len(comp))
    else:
        for comp in nx.connected_components(G):
            sizes.append(len(comp))
    sizes = sorted(sizes, reverse=True)[:20]
    if sizes:
        axes[0].bar(range(1, len(sizes) + 1), sizes, color="#9467bd")
        axes[0].set_xlabel("Component Rank")
        axes[0].set_ylabel("Size (nodes)")
    else:
        axes[0].text(0.5, 0.5, "No components", ha="center")
        axes[0].set_xticks([])
        axes[0].set_yticks([])

    axes[1].set_title("Community Sizes (top 20)")
    comm = summary.get("communities", {})
    if isinstance(comm, dict):
        csizes = comm.get("sizes", [])[:20]
        if csizes:
            axes[1].bar(range(1, len(csizes) + 1), csizes, color="#8c564b")
            axes[1].set_xlabel("Community Rank")
            axes[1].set_ylabel("Size (nodes)")
        else:
            axes[1].text(0.5, 0.5, "No communities detected", ha="center")
            axes[1].set_xticks([])
            axes[1].set_yticks([])
    else:
        axes[1].text(0.5, 0.5, "No communities data", ha="center")
        axes[1].set_xticks([])
        axes[1].set_yticks([])

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _draw_triadic_census_page(pdf: PdfPages, triadic_census: Dict[str, int]):
    if not triadic_census:
        return
    fig = plt.figure(figsize=_figsize_portrait())
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.set_title("Triadic Census (Directed)", fontsize=14)
    items = sorted(triadic_census.items(), key=lambda kv: kv[1], reverse=True)
    col_labels = ["Triad", "Count"]
    table_data = [[k, f"{v:,}"] for k, v in items]
    table = ax.table(cellText=table_data, colLabels=col_labels, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.2)
    pdf.savefig(fig)
    plt.close(fig)

def generate_pdf_report(
    input_path: str,
    output_pdf_path: str,
    betweenness_k: int = 64,
    max_exact_apl: int = 5000,
    triads_max_n: int = 1200,
) -> Dict:
    """
    Generate a single, self-contained PDF report summarizing the graph.
    Returns the summary dictionary of computed metrics.
    """
    G, U, directed = load_and_simplify(input_path)

    # summaries
    summary = compute_basic_stats(G, U, directed, max_exact_apl)
    assort = compute_assortativity(U)
    summary.update(assort)

    # distributions
    type_df, rel_df = compute_distributions(G)

    # centralities
    cent_df = compute_centralities(G, directed, betweenness_k)

    # components
    _ = compute_components(G)  # computed for potential future use

    # communities (undirected projection)
    comm_df, comm_summary = compute_communities(U)
    summary["communities"] = comm_summary

    # triads (small directed graphs)
    summary["triadic_census"] = directed_triads(G if directed else nx.DiGraph(U), triads_max_n)

    with PdfPages(output_pdf_path) as pdf:
        _draw_summary_page(pdf, input_path, summary, cent_df)
        _draw_graph_overview_page(pdf, G, U, comm_df)
        _draw_degree_distribution_page(pdf, G)
        _draw_centrality_bars_page(pdf, cent_df)
        _draw_distributions_page(pdf, type_df, rel_df)
        _draw_components_communities_page(pdf, G, summary)
        _draw_triadic_census_page(pdf, summary.get("triadic_census", {}))

    return summary

# ------------------------- interactive entrypoint -------------------------

def _suggest_pdf_path(gexf_path: str) -> str:
    base, _ = os.path.splitext(gexf_path)
    return f"{base}_report.pdf"


if __name__ == "__main__":
    inp = "research_graph.gexf"
    default_out = _suggest_pdf_path(inp)
    outp = "research_graph_report.pdf"
    if not outp:
        outp = default_out
    os.makedirs(os.path.dirname(outp) or ".", exist_ok=True)
    generate_pdf_report(inp, outp)
    print(f"Report saved to: {outp}")
