import pandas as pd
import networkx as nx
import igraph as ig
import leidenalg
from pyvis.network import Network
import json
import os
import matplotlib.cm as cm
import matplotlib.colors as colors

# Sentinel cluster id for passive hubs — must match validator.py / evaluate_xai.py
HUB_CLUSTER = 99


def _nx_to_igraph_undirected(G_nx: nx.Graph):
    """
    Converts a NetworkX graph to an igraph Graph, preserving node names
    and 'Weight' attributes. Employs undirected projection (required by
    Leiden ModularityVertexPartition) according to the Max-Weight Rule
    defined in the Formal Background chapter.

    Returns (ig_graph, name_to_vid) for cluster resolution.
    """
    G_und = nx.Graph()
    for u, v, data in G_nx.edges(data=True): # Use G_clean.edges in evaluate_xai.py
        if G_und.has_edge(u, v):
            G_und[u][v]['Weight'] = max(G_und[u][v]['Weight'], data.get('Weight', 1.0))
        else:
            G_und.add_edge(u, v, **data)

    nodes = list(G_und.nodes())
    name_to_vid = {name: idx for idx, name in enumerate(nodes)}

    ig_graph = ig.Graph(n=len(nodes), directed=False)
    ig_graph.vs["_nx_name"] = nodes

    edges = []
    weights = []
    for u, v, data in G_und.edges(data=True):
        edges.append((name_to_vid[u], name_to_vid[v]))
        weights.append(float(data.get("Weight", 1)))

    ig_graph.add_edges(edges)
    ig_graph.es["Weight"] = weights

    return ig_graph, name_to_vid


def _run_leiden(G_clean: nx.DiGraph, resolution_param: float, seed: int = 42):
    """
    Executes the Leiden algorithm on the hub-free projection of G_clean,
    optimising for ModularityVertexPartition (Implementation §Stage 2).

    Returns:
        partition  : dict mapping node_name → cluster_id  (0-indexed int)
        modularity : float Q score ∈ (-0.5, 1.0)
    """
    if len(G_clean) == 0:
        return {}, 0.0

    ig_graph, name_to_vid = _nx_to_igraph_undirected(G_clean)
    vid_to_name = {v: k for k, v in name_to_vid.items()}

    leiden_part = leidenalg.find_partition(
        ig_graph,
        leidenalg.ModularityVertexPartition,
        weights="Weight",
        seed=seed,
        n_iterations=-1,   # run until convergence
    )

    # Resolve integer cluster assignments (0-indexed) back to file names
    partition = {
        vid_to_name[vid]: cid
        for vid, cid in enumerate(leiden_part.membership)
    }

    # Compute baseline Q-score (Implementation §A003 compliance)
    modularity_q = ig_graph.modularity(leiden_part.membership, weights="Weight")

    return partition, modularity_q


def run_architect(edges_path: str = 'edges.csv', output_path: str = 'clusters.json'):
    print("="*60)
    print("ARCHITECT V4.0 - Directed Graph Community Detection (Leiden)")
    print("="*60)

    if not os.path.exists(edges_path):
        print(f"Error: '{edges_path}' not found. Run mapper.py first.")
        return

    df = pd.read_csv(edges_path)
    # Use DiGraph for directed graph analysis
    G = nx.from_pandas_edgelist(df, 'Source', 'Target', 'Weight', create_using=nx.DiGraph())

    print(f"[1] Directed Graph Constructed: {len(G.nodes())} nodes, {len(G.edges())} edges")

    # Passive Hub Suppression (Implementation §Stage 2 / Design NFR3)
    in_degree_centrality = nx.in_degree_centrality(G)
    threshold = pd.Series(in_degree_centrality).quantile(0.99)

    # Nodes above threshold are classified as utilities rather than feature domains
    passive_hubs = sorted(
        [node for node, cent in in_degree_centrality.items() if cent >= threshold],
        key=lambda n: -in_degree_centrality[n]
    )

    # ── [XAI] GLOBAL EXPLANATION — Transparent Hub Suppression ──────────────
    XAI = "\033[95m[XAI]\033[0m"   # magenta tag, gracefully strips on non-TTY
    _B  = lambda t: f"\033[1m{t}\033[0m"   # bold
    _D  = lambda t: f"\033[2m{t}\033[0m"   # dim
    _G  = lambda t: f"\033[92m{t}\033[0m"  # green
    _Y  = lambda t: f"\033[93m{t}\033[0m"  # yellow
    print()
    print(f"{XAI} {'─'*58}")
    print(f"{XAI}  {_B('GLOBAL EXPLANATION')}  ·  Passive Hub Suppression")
    print(f"{XAI} {'─'*58}")
    print(f"{XAI}  Strategy   : in-degree centrality ≥ {_B('99th percentile')}")
    print(f"{XAI}  Threshold  : {_B(f'{threshold:.6f}')}  "
          f"{_D(f'(only the top {len(passive_hubs)} node(s) of {len(G.nodes())} qualify)')}")
    print(f"{XAI}  Rationale  : Nodes above this threshold are imported by an"
          f" unusually large fraction")
    print(f"{XAI}             : of the codebase. They act as \033[3mglobal utilities\033[0m — not"
          f" feature owners.")
    print(f"{XAI}             : Keeping them in clustering attracts all other nodes"
          f" toward them,")
    print(f"{XAI}             : masking real functional boundaries. They are reattached"
          f" as Cluster 99.")
    print(f"{XAI} {'─'*58}")
    print(f"{XAI}  Suppressed {_B(str(len(passive_hubs)))} node(s)  "
          f"→  assigned to {_Y('Cluster 99 (Passive Hub)')}:")
    print(f"{XAI}")
    for i, node in enumerate(passive_hubs):
        cent   = in_degree_centrality[node]
        n_in   = G.in_degree(node)
        n_out  = G.out_degree(node)
        pct    = cent * 100
        is_last = (i == len(passive_hubs) - 1)
        tree   = "└─" if is_last else "├─"
        bar_w  = int(pct / 2.5)          # scale 100 % → 40 chars
        bar    = _G("█" * bar_w) + _D("░" * (40 - bar_w))
        rationale = (
            f"imported by {pct:.1f}% of all nodes; "
            f"{n_in} incoming / {n_out} outgoing edges. "
            f"Acts as a {'read-only data model' if n_out == 0 else 'global utility'} "
            f"— not a feature owner."
        )
        print(f"{XAI}   {tree} {_B(node[:40]):<42}")
        print(f"{XAI}       centrality  [{bar}] {_B(f'{cent:.4f}')} ({pct:.1f}% reach)")
        print(f"{XAI}       {_D('Rationale:')} {rationale}")
        if not is_last:
            print(f"{XAI}")
    print(f"{XAI} {'─'*58}")
    print()
    print(f"[2] Passive Hub Suppression: {len(passive_hubs)} passive hub(s) removed "
          f"(threshold={threshold:.4f}, see [XAI] log above)")
    print(f"    (Preserving orchestrators with high out-degree for clustering)")

    G_clean = G.copy()
    G_clean.remove_nodes_from(passive_hubs)

    print(f"[3] Executing Leiden on Directed Graph (seed=42, until convergence)...")

    partition, modularity_q = _run_leiden(G_clean, resolution_param=1.0, seed=42)

    # Compute modularity BEFORE reattaching passive hubs — partition must only contain nodes present in G_clean (hub-free) at this point.
    # Q ∈ (-0.5, 1.0): > 0.30 = meaningful structure, > 0.70 = excellent separation.
    print(f"[3.5] Partition Modularity (Q): {modularity_q:.4f}  "
          f"(0.0–0.3 = weak  |  0.3–0.7 = meaningful  |  >0.7 = strong)")

    # Reattach passive hubs
    for hub in passive_hubs:
        partition[hub] = HUB_CLUSTER

    with open(output_path, 'w') as f:
        json.dump(partition, f)
    print(f"[4] Clustering Complete. Q={modularity_q:.4f}. Exported assignments to '{output_path}'.")

    visualize_graph(G, partition)


def visualize_graph(G, partition):
    """Generates an interactive HTML graph with directed edges (arrows)"""
    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white",
                  select_menu=True, directed=True)

    unique_clusters = set(partition.values())
    try:
        import matplotlib
        cmap = matplotlib.colormaps['viridis']
    except:
        cmap = cm.get_cmap('viridis')

    for node in G.nodes():
        cluster_id = partition.get(node, 0)
        if cluster_id == HUB_CLUSTER:
            color = "#ff0000" # red for Hubs
            size = 25
        else:
            # Map cluster index to a color
            # We normalize cluster_id to [0,1]
            c_norm = (cluster_id % len(unique_clusters)) / max(1, len(unique_clusters)-1)
            rgba = cmap(c_norm)
            color = colors.to_hex(rgba)
            size = 15

        net.add_node(node, label=node, title=f"Cluster: {cluster_id}", color=color, size=size)

    for edge in G.edges(data=True):
        width = edge[2]['Weight'] * 2
        # Add directed edges with arrows (Source -> Target)
        net.add_edge(edge[0], edge[1], value=width, color="#444444", arrows='to')

    # Configure physics for better directed graph layout
    net.set_options("""
    {
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -50,
          "centralGravity": 0.01,
          "springLength": 100,
          "springConstant": 0.08
        },
        "maxVelocity": 50,
        "solver": "forceAtlas2Based",
        "timestep": 0.35,
        "stabilization": {"iterations": 150}
      }
    }
    """)

    net.save_graph("graph.html")
    print(f"[5] Visualization saved to 'graph.html'")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run the architect community detection")
    parser.add_argument("--edges", default="edges.csv", help="Path to input edges.csv")
    parser.add_argument("--output", default="clusters.json", help="Path to output clusters.json")
    args = parser.parse_args()
    
    run_architect(args.edges, args.output)