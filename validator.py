"""
validator.py - Architectural Linter for Microservice Readiness

Part of dissertation: "Automated Refactoring of Monolithic Architectures"

Usage:
    python validator.py
    python validator.py --clusters clusters.json --edges edges.csv

Checks:
    [A001] Death Spiral    - Detects circular dependencies (DAG violation)
    [A002] Cohesion Audit  - Measures internal vs. cross-boundary coupling
    [A003] Modularity      - Measures graph-intrinsic cluster separation quality (Q score)
"""

import json
import os
import sys
import argparse
import pandas as pd
import networkx as nx
import community.community_louvain as community_louvain
from collections import defaultdict

# ─────────────────────────────────────────────────────────────────
# ANSI Colour Codes (gracefully degrade on non-TTY terminals)
# ─────────────────────────────────────────────────────────────────
USE_COLOUR = sys.stdout.isatty()

def _c(code, text):
    return f"\033[{code}m{text}\033[0m" if USE_COLOUR else text

def green(t):   return _c("92", t)
def yellow(t):  return _c("93", t)
def red(t):     return _c("91", t)
def bold(t):    return _c("1",  t)
def dim(t):     return _c("2",  t)
def cyan(t):    return _c("96", t)

# ─────────────────────────────────────────────────────────────────
# Formatting Helpers
# ─────────────────────────────────────────────────────────────────
W = 68  # line width

def rule(char="─"):
    return dim(char * W)

def header(title):
    pad = (W - len(title) - 2) // 2
    return f"{dim('─' * pad)} {bold(title)} {dim('─' * (W - pad - len(title) - 2))}"

def badge_pass(label="PASS"):
    return green(f"  ✔  {label}")

def badge_warn(label="WARNING"):
    return yellow(f"  ⚠  {label}")

def badge_fail(label="FAILED"):
    return red(f"  ✖  {label}")

def info(msg):
    return f"     {dim('│')} {msg}"

def result_line(label, value, width=36):
    return f"     {dim('·')} {label:<{width}} {bold(value)}"

# ─────────────────────────────────────────────────────────────────
# Ground Truth Label Decoder
# ─────────────────────────────────────────────────────────────────
LIBRARY_PREFIXES = {'flask', 'requests', 'werkzeug', 'urllib3'}

def get_ground_truth_label(filename: str) -> str:
    """
    Infers the 'real' architectural boundary from a mangled filename.

    Examples:
        flask_app.py          → 'flask'      (library-level label)
        conduit_user_models.py → 'conduit_user'  (domain-level label)
    """
    name_parts = filename.replace('.py', '').split('_')
    if name_parts[0] in LIBRARY_PREFIXES:
        return name_parts[0]
    if len(name_parts) >= 2:
        return f"{name_parts[0]}_{name_parts[1]}"
    return name_parts[0]

# ─────────────────────────────────────────────────────────────────
# CHECK A001 — Death Spiral (Circular Dependency Detection)
# ─────────────────────────────────────────────────────────────────
def check_death_spiral(G: nx.DiGraph) -> bool:
    """
    Enforces the Directed Acyclic Graph (DAG) property using Johnson's Algorithm.
    (Implementation §A001)
    """
    print(f"\n{header('A001 · DEATH SPIRAL CHECK  (Circular Dependency Scan)')}")

    cycles = [c for c in nx.simple_cycles(G) if len(c) > 1]

    if not cycles:
        print(badge_pass("PASS  —  Directed Acyclic Graph confirmed"))
        print(info(green("Zero circular dependencies detected.")))
        print(info("All modules form a strict dependency hierarchy."))
        print(info("This codebase is structurally ready for service extraction."))
        return True

    # Sort by length so the tightest (most severe) loops appear first
    cycles.sort(key=len)

    print(badge_fail(f"BUILD FAILED  —  {len(cycles)} circular dependency chain(s) found"))
    print(info(red("Modules involved in a cycle cannot be safely isolated.")))
    print(info("Extracting them into separate microservices will cause"))
    print(info("deadlocks, import loops, or infinite network call chains."))
    print()
    print(info(bold("── Offending Cycles (worst first) ─────────────────────────")))

    for i, cycle in enumerate(cycles[:5]):   # Show top 5 most critical
        flow = " → ".join(cycle) + f" → {cycle[0]}"
        severity = red("CRITICAL") if len(cycle) == 2 else yellow("HIGH    ")
        print(info(f"  [{severity}] #{i+1} ({len(cycle)}-node loop)"))
        print(info(f"           {dim(flow)}"))

    if len(cycles) > 5:
        print(info(dim(f"  … and {len(cycles) - 5} more cycle(s) not shown.")))

    print()
    print(info(bold("── Remediation ─────────────────────────────────────────────")))
    print(info("  1. Identify the dependency that closes the loop (the last →)."))
    print(info("  2. Introduce a shared abstraction (interface / event bus)     "))
    print(info("     so both modules depend on it, not on each other.           "))
    print(info("  3. Re-run architect.py after breaking the cycle.              "))

    return False

# ─────────────────────────────────────────────────────────────────
# CHECK A002 — Microservice Cohesion Audit
# ─────────────────────────────────────────────────────────────────
def check_cohesion(G: nx.DiGraph, cluster_map: dict) -> bool:
    """
    Computes boundary cohesion and checks against the 70% threshold.
    (Design Specification §NFR2)
    """
    print(f"\n{header('A002 · COHESION AUDIT  (Boundary Integrity Analysis)')}")

    internal, external = 0, 0
    leaky_pairs = defaultdict(int)   # (cluster_u, cluster_v) → edge count

    for u, v in G.edges():
        c_u = cluster_map.get(u, -1)
        c_v = cluster_map.get(v, -1)
        if c_u == c_v:
            internal += 1
        else:
            external += 1
            leaky_pairs[(c_u, c_v)] += 1

    total = internal + external
    if total == 0:
        print(badge_warn("SKIPPED  —  No edges found in graph"))
        return False

    cohesion = (internal / total) * 100
    bar_filled = int(cohesion / 5)   # 20-char bar
    bar = green("█" * bar_filled) + dim("░" * (20 - bar_filled))

    print(result_line("Total dependency edges", str(total)))
    print(result_line("Internal (same service)", f"{internal}  ({cohesion:.1f}%)", 36))
    print(result_line("External (cross-service)", f"{external}  ({100 - cohesion:.1f}%)"))
    print(f"     {dim('·')} Cohesion  [{bar}]  {bold(f'{cohesion:.1f}%')}")
    print()

    if cohesion > 70:
        print(badge_pass(f"HEALTHY  —  Extraction Ready  ({cohesion:.1f}% internal cohesion)"))
        print(info(green("Dependencies are well-contained within proposed boundaries.")))
        print(info("Anticipate minimal inter-service network overhead post-split."))
        return True
    else:
        print(badge_warn(f"LEAKY BOUNDARIES  —  Cohesion only {cohesion:.1f}%"))
        print(info(yellow("Over 30% of dependencies cross proposed service boundaries.")))
        print(info("Extracting now will cause severe network latency and tight"))
        print(info("runtime coupling — effectively a distributed monolith."))
        print()

        # Surface the worst cross-boundary coupling pairs
        if leaky_pairs:
            sorted_leaks = sorted(leaky_pairs.items(), key=lambda x: -x[1])
            print(info(bold("── Leakiest Cross-Boundary Pairs ───────────────────────────")))
            for (c_u, c_v), count in sorted_leaks[:5]:
                label_u = f"Cluster {c_u}" if c_u != 99 else "Passive Hub"
                label_v = f"Cluster {c_v}" if c_v != 99 else "Passive Hub"
                print(info(f"  {red(str(count)+'x')}  {label_u} → {label_v}"))

        print()
        print(info(bold("── Remediation ─────────────────────────────────────────────")))
        print(info("  1. Investigate the leakiest pairs above (highest edge counts)."))
        print(info("  2. Consider merging those clusters or moving shared files     "))
        print(info("     into a dedicated 'shared-kernel' microservice.             "))
        print(info("  3. Lower resolution in architect.py to produce fewer,        "))
        print(info("     coarser clusters with stronger internal cohesion.          "))
        return False


# ─────────────────────────────────────────────────────────────────
# CHECK A003 — Modularity Score (Graph-Intrinsic Cluster Quality)
# ─────────────────────────────────────────────────────────────────
def check_modularity(G: nx.DiGraph, cluster_map: dict) -> bool:
    """
    Computes Newman-Girvan modularity Q for the hub-free projection to
    independently audit Leiden assignments. (Implementation §A003)
    """
    print(f"\n{header('A003 · MODULARITY CHECK  (Graph-Intrinsic Cluster Quality)')}")

    # ── Reproduce exactly the graph scope that architect.py used ──────────────
    # architect.py computed Q on G_undirected (hub-excluded subgraph) BEFORE
    # reattaching passive hubs. We must do the same here — including hub nodes
    # in the graph while excluding them from the partition causes all hub↔cluster
    # edges to be counted as inter-community noise, artificially suppressing Q.
    hub_nodes = {n for n, c in cluster_map.items() if c == 99}
    non_hub_nodes = [n for n in G.nodes() if n not in hub_nodes]

    G_undir = nx.Graph()
    for u, v, data in G.subgraph(non_hub_nodes).edges(data=True):
        if G_undir.has_edge(u, v):
            G_undir[u][v]['Weight'] = max(G_undir[u][v]['Weight'], data.get('Weight', 1.0))
        else:
            G_undir.add_edge(u, v, **data)

    # Build the partition restricted to nodes in the hub-free subgraph.
    partition = {
        n: c for n, c in cluster_map.items()
        if n in G_undir.nodes() and c != 99
    }

    if not partition:
        print(badge_warn("SKIPPED  —  No valid non-hub nodes found in partition"))
        return False

    # Cover any graph nodes absent from cluster_map (edge case: new nodes added
    # after clustering). Assign them a dedicated "unclustered" sentinel (-1).
    for node in G_undir.nodes():
        if node not in partition:
            partition[node] = -1

    try:
        q = community_louvain.modularity(partition, G_undir, weight='Weight')
    except Exception as e:
        print(badge_warn(f"SKIPPED  —  Modularity computation error: {e}"))
        return False

    # Visual Q gauge (clamped to 0–1 for rendering)
    q_display = max(0.0, min(1.0, q))
    bar_filled = int(q_display * 20)
    bar = green("█" * bar_filled) + dim("░" * (20 - bar_filled))

    n_clusters = len(set(v for v in cluster_map.values() if v != 99))
    print(result_line("Clusters evaluated (excl. hubs)", str(n_clusters)))
    print(result_line("Nodes in scored partition",       str(len(partition))))
    print(result_line("Modularity Score (Q)",
                      f"{q:+.4f}  (−0.5 = anti-structured → +1.0 = perfect)"))
    print(f"     {dim('·')} Q gauge   [{bar}]  {bold(f'{q:.4f}')}")
    print()

    if q > 0.7:
        print(badge_pass(f"STRONG  —  Q = {q:.4f}  Excellent community separation"))
        print(info(green("Clusters have very dense internal edges and sparse external ones.")))
        print(info("Each proposed microservice is highly self-contained structurally."))
        return True
    elif q > 0.3:
        print(badge_pass(f"MEANINGFUL  —  Q = {q:.4f}  Clear community structure"))
        print(info(green("The partition reflects genuine structural fault lines.")))
        print(info("Acceptable modularity for microservice decomposition."))
        return True
    elif q > 0.0:
        print(badge_warn(f"WEAK  —  Q = {q:.4f}  Marginal community structure"))
        print(info(yellow("Clusters are only weakly separated in the dependency graph.")))
        print(info("Boundaries exist but are not strongly enforced by the code structure."))
        print()
        print(info(bold("── Remediation ─────────────────────────────────────────────")))
        print(info("  1. Lower resolution in architect.py (try 0.8–1.2) to produce    "))
        print(info("     fewer, larger clusters with stronger internal cohesion.       "))
        return False
    else:
        print(badge_fail(f"NO STRUCTURE  —  Q = {q:.4f}  Graph lacks community organisation"))
        print(info(red("A Q ≤ 0 means the partition is no better than random assignment.")))
        print(info("The dependency graph may be too sparse, too dense, or too noisy."))
        print()
        print(info(bold("── Remediation ─────────────────────────────────────────────")))
        print(info("  1. Inspect edges.csv — check for missing or spurious edges.     "))
        print(info("  2. Re-run mapper.py to verify import resolution is correct.     "))
        return False

# ─────────────────────────────────────────────────────────────────
# XAI FEATURE 2 — Local Explanation (Modularity Delta ΔQ)
# ─────────────────────────────────────────────────────────────────
def explain_node_placement(G: nx.DiGraph, cluster_map: dict, target_node: str) -> None:
    """
    [XAI] Local Explanation — Modularity Delta (ΔQ) Node Attribution.
    Quantifies the impact of moving a node on the global Q-score.
    (Implementation §XAI Feature 2)
    """
    print(f"\n{rule('═')}")
    print(bold(f"  [XAI]  LOCAL EXPLANATION  ·  Modularity Delta (ΔQ)".center(W)))
    print(rule('═'))

    # ── Validate target ───────────────────────────────────────────
    if target_node not in G:
        print(f"\n{badge_fail('NOT FOUND')}  '{target_node}' does not appear in the dependency graph.")
        print(info("Hint: check spelling against edges.csv — values are as-parsed filenames."))
        return

    assigned_cluster = cluster_map.get(target_node)
    if assigned_cluster is None:
        print(f"\n{badge_fail('NOT CLUSTERED')}  '{target_node}' found in graph but not in clusters.json.")
        return
    if assigned_cluster == 99:
        print(f"\n{badge_warn('HUB NODE')}  '{target_node}' is a Passive Hub (Cluster 99).")
        print(info("ΔQ analysis is only meaningful for non-hub nodes that participated in clustering."))
        return

    print(f"\n{header(f'Target Node  ·  {target_node}')}")
    print(result_line("File",             target_node))
    print(result_line("Assigned cluster", str(assigned_cluster)))
    print(result_line("In-degree",        str(G.in_degree(target_node))))
    print(result_line("Out-degree",       str(G.out_degree(target_node))))
    print()

# ── Build hub-free subgraph — mirrors clustering phase ────────
    hub_nodes     = {n for n, c in cluster_map.items() if c == 99}
    non_hub_nodes = [n for n in G.nodes() if n not in hub_nodes]

    # Build undirected projection with max-weight rule.
    # Must match architect.py exactly — to_undirected() sums
    # bidirectional weights by default which inflates Q.
    G_clean = nx.Graph()
    for u, v, data in G.subgraph(non_hub_nodes).edges(data=True):
        if G_clean.has_edge(u, v):
            G_clean[u][v]['Weight'] = max(G_clean[u][v]['Weight'], data.get('Weight', 1.0))
        else:
            G_clean.add_edge(u, v, **data)

    # Build the baseline partition restricted to the hub-free subgraph.
    base_partition = {
        n: c for n, c in cluster_map.items()
        if n in G_clean.nodes() and c != 99
    }
    # Cover any graph nodes absent from cluster_map.
    for node in G_clean.nodes():
        if node not in base_partition:
            base_partition[node] = -1

    if target_node not in G_clean:
        print(badge_warn("Node is not part of the hub-free subgraph."))
        print(info("Cannot compute ΔQ — the node has no non-hub edges."))
        return

    # ── Compute baseline Q ────────────────────────────────────────
    try:
        q_baseline = community_louvain.modularity(base_partition, G_clean, weight='Weight')
    except Exception as e:
        print(badge_warn(f"Could not compute baseline Q: {e}"))
        return

    print(result_line("Baseline Modularity (Q)", f"{q_baseline:+.6f}"))
    print()

    # ── Discover adjacent clusters ────────────────────────────────
    # All clusters reachable from target_node via its in/out neighbours,
    # excluding Cluster 99, its own cluster, and untracked nodes.
    adjacent_clusters: set[int] = set()
    for nbr in list(G.successors(target_node)) + list(G.predecessors(target_node)):
        c = cluster_map.get(nbr)
        if c is not None and c != 99 and c != assigned_cluster:
            adjacent_clusters.add(c)

    if not adjacent_clusters:
        print(badge_warn("No adjacent non-hub clusters found."))
        print(info("This node has no edges to nodes in any other cluster."))
        print(info("Its assignment cannot be counterfactually challenged — it is isolated."))
        print(f"\n{rule()}\n")
        return

    # ── Compute ΔQ for each candidate cluster ────────────────────
    delta_q_results: list[tuple[int, float]] = []
    for cand_cluster in sorted(adjacent_clusters):
        mod_partition = dict(base_partition)
        mod_partition[target_node] = cand_cluster
        try:
            q_mod = community_louvain.modularity(mod_partition, G_clean, weight='Weight')
            delta_q = q_mod - q_baseline
            delta_q_results.append((cand_cluster, delta_q))
        except Exception:
            continue

    if not delta_q_results:
        print(badge_warn("ΔQ computation failed for all candidate clusters."))
        print(f"\n{rule()}\n")
        return

    # Sort: most negative ΔQ first (largest cost of moving = strongest justification)
    delta_q_results.sort(key=lambda x: x[1])
    best_alt_cluster, best_alt_dq = delta_q_results[0]

    # ── Render ΔQ breakdown ───────────────────────────────────────
    BAR_W = 30
    max_abs_dq = max(abs(dq) for _, dq in delta_q_results) or 1.0

    print(info(bold("── Modularity Delta (ΔQ) per candidate cluster  (hub moves excluded) ─")))
    print(info(dim("  ΔQ < 0 means moving this node REDUCES global modularity (bad move).")))
    print(info(dim("  The more negative, the more firmly this node belongs in its cluster.")))
    print()

    for cid, dq in delta_q_results:
        filled    = int(abs(dq) / max_abs_dq * BAR_W)
        bar_color = red if dq < 0 else green
        bar_body  = bar_color("█" * filled) + dim("░" * (BAR_W - filled))
        sign_str  = f"{dq:+.6f}"
        tag       = bold(cyan(" ◀ BEST ALT")) if cid == best_alt_cluster else ""
        print(f"     {dim('·')} Cluster {bold(str(cid)):<12}"
              f" [{bar_body}] {bold(sign_str)}{tag}")

    print()
    print(info(bold("── Interpretation ─────────────────────────────────────────────────")))
    print()

    if best_alt_dq < 0:
        loss = abs(best_alt_dq)
        print(info(green(
            f"  Assignment CONFIRMED: '{target_node}' is optimally placed in Cluster {assigned_cluster}."
        )))
        print(info(green(
            f"  Moving this node to the next best cluster (Cluster {best_alt_cluster})"
        )))
        print(info(green(
            f"  would reduce global graph modularity by {bold(f'{loss:.6f}')} (ΔQ = {best_alt_dq:+.6f})."
        )))
        print(info(green(
            "  The Leiden algorithm's placement maximises the global Q objective."
        )))
    elif best_alt_dq > 0:
        print(info(yellow(
            f"  Note: moving '{target_node}' to Cluster {best_alt_cluster} would INCREASE Q"
        )))
        print(info(yellow(
            f"  by {bold(f'{best_alt_dq:.6f}')} (ΔQ = {best_alt_dq:+.6f})."
        )))
        print(info(
            "  This node may be a misclassification candidate. Consider re-running"
        ))
        print(info(
            "  architect.py with a different seed or inspecting the edge structure."
        ))
    else:
        print(info(dim(
            f"  Moving '{target_node}' to Cluster {best_alt_cluster} would leave Q unchanged."
        )))
        print(info(
            "  The assignment is modularly neutral — the node sits on a boundary."
        ))

    print(f"\n{rule()}\n")


# ─────────────────────────────────────────────────────────────────
# XAI FEATURE 3 — Counterfactual What-If Analysis
# ─────────────────────────────────────────────────────────────────
def simulate_edge_removal(
    G: nx.DiGraph,
    cluster_map: dict,
    source: str,
    target: str,
) -> None:
    """
    [XAI] Counterfactual Analysis — What-If Edge Removal.

    Temporarily removes the directed edge source→target from the graph,
    recomputes the A002 Cohesion Score, and reports the delta alongside
    a FAILED→PASSED verdict if the removal would tip the audit result.
    """
    print(f"\n{rule('═')}")
    print(bold("  [XAI]  COUNTERFACTUAL ANALYSIS  ·  What-If Edge Removal".center(W)))
    print(rule('═'))

    # ── Validate inputs ──────────────────────────────────────────
    errors = []
    if source not in G:
        errors.append(f"Source '{source}' not found in graph.")
    if target not in G:
        errors.append(f"Target '{target}' not found in graph.")
    if errors:
        for e in errors:
            print(f"\n{badge_fail('NOT FOUND')}  {e}")
        return

    if not G.has_edge(source, target):
        print(f"\n{badge_fail('NO EDGE')}  "
              f"No directed edge exists from '{source}' → '{target}'.")
        print(info("Hint: direction matters — check edges.csv for the exact Source/Target order."))
        return

    edge_data  = G[source][target]
    edge_weight = edge_data.get('Weight', 1)

    print(f"\n{header(f'Simulating removal of edge  {source} → {target}')}")
    print(result_line("Source",      source))
    print(result_line("Target",      target))
    print(result_line("Edge weight", str(edge_weight)))
    print()

    # ── Helper: cohesion score on an arbitrary graph ──────────────
    def _cohesion(graph: nx.DiGraph) -> tuple[int, int, float]:
        internal, external = 0, 0
        for u, v in graph.edges():
            c_u = cluster_map.get(u, -1)
            c_v = cluster_map.get(v, -1)
            if c_u == c_v:
                internal += 1
            else:
                external += 1
        total = internal + external
        score = (internal / total * 100) if total else 0.0
        return internal, total, score

    # ── Current cohesion ─────────────────────────────────────────
    curr_int, curr_total, curr_score = _cohesion(G)

    # ── Simulated cohesion (edge removed) ────────────────────────
    G_sim = G.copy()
    G_sim.remove_edge(source, target)
    sim_int, sim_total, sim_score = _cohesion(G_sim)

    delta = sim_score - curr_score
    THRESHOLD = 70.0
    curr_pass = curr_score > THRESHOLD
    sim_pass  = sim_score  > THRESHOLD

    # ── Render bars ──────────────────────────────────────────────
    BAR_W = 20

    def _bar(score: float, passed: bool) -> str:
        filled = int(score / 5)
        colour = green if passed else red
        return colour("█" * filled) + dim("░" * (BAR_W - filled))

    curr_bar = _bar(curr_score, curr_pass)
    sim_bar  = _bar(sim_score,  sim_pass)
    delta_str = f"+{delta:.1f}pp" if delta >= 0 else f"{delta:.1f}pp"
    delta_col = green(delta_str) if delta > 0 else (red(delta_str) if delta < 0 else dim(delta_str))

    print(info(bold("── A002 Cohesion Score  (internal edges / total edges × 100) ───────")))
    print()
    print(f"     {dim('·')} Current   [{curr_bar}]  "
          f"{bold(f'{curr_score:.1f}%')}   "
          f"{'(' + green('PASS') + ')' if curr_pass else '(' + red('FAIL') + ')'}")
    print(f"     {dim('·')} Simulated [{sim_bar}]  "
          f"{bold(f'{sim_score:.1f}%')}   "
          f"{'(' + green('PASS') + ')' if sim_pass else '(' + red('FAIL') + ')'}")
    print()
    print(result_line("Delta (simulated − current)", delta_col, 36))
    print(result_line("Current internal edges",      f"{curr_int} / {curr_total}"))
    print(result_line("Simulated internal edges",    f"{sim_int}  / {sim_total}"))
    print()

    print(info(bold("── Verdict ─────────────────────────────────────────────────────────")))
    print()

    if not curr_pass and sim_pass:
        print(badge_pass(f"FLIP DETECTED  —  A002 changes FAILED → PASSED after removal"))
        print(info(green(
            f"  Severing '{source}' → '{target}' pushes cohesion from"
        )))
        print(info(green(
            f"  {curr_score:.1f}% to {sim_score:.1f}%, crossing the 70% readiness threshold."
        )))
        print(info(green(
            "  This edge is a cross-boundary coupling bottleneck. Removing"
        )))
        print(info(green(
            "  it (e.g., via an event bus, shared-kernel, or API contract)"
        )))
        print(info(green(
            "  would make this partition extraction-ready."
        )))
    elif curr_pass and not sim_pass:
        print(badge_warn("REGRESSION  —  Removing this edge would BREAK A002 (PASSED → FAILED)"))
        print(info(yellow(
            f"  This edge is an intra-cluster dependency that contributes to cohesion."
        )))
        print(info(yellow(
            f"  Removing it would expose hidden cross-cluster leakage elsewhere."
        )))
    elif curr_pass and sim_pass:
        direction = "slightly improve" if delta > 0 else ("slightly reduce" if delta < 0 else "not change")
        print(badge_pass(f"NO FLIP  —  A002 remains PASSED {'(marginally improved)' if delta > 0 else ''}" ))
        print(info(green(
            f"  Removing this edge would {direction} cohesion by {abs(delta):.1f}pp"
            f" ({curr_score:.1f}% → {sim_score:.1f}%)."
        )))
        print(info("  The audit result stays PASSED; this dependency is not critical"))
        print(info("  to the boundary structure but is still worth reviewing."))
    else:
        direction = "improve" if delta > 0 else ("worsen" if delta < 0 else "not change")
        print(badge_fail(f"NO FLIP  —  A002 remains FAILED after removal"))
        print(info(yellow(
            f"  Cohesion would {direction} by {abs(delta):.1f}pp "
            f"({curr_score:.1f}% → {sim_score:.1f}%), but stays below"
        )))
        print(info(yellow(
            f"  the 70% readiness threshold. More restructuring is needed."
        )))
        print(info("  Use --explain on the worst cross-boundary files to find"))
        print(info("  further refactoring candidates."))

    print(f"\n{rule('═')}\n")


# ─────────────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Architectural Linter — Microservice Readiness Audit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python validator.py\n"
            "  python validator.py --clusters clusters.json --edges edges.csv\n"
            "  python validator.py --explain conduit_database.py\n"
            "  python validator.py --what-if conduit_articles_views.py conduit_database.py"
        )
    )
    parser.add_argument("--clusters", default="clusters.json",
                        help="Path to Louvain cluster assignments JSON (default: clusters.json)")
    parser.add_argument("--edges", default="edges.csv",
                        help="Path to directed dependency graph CSV (default: edges.csv)")

    # ── XAI arguments ────────────────────────────────────────────
    parser.add_argument(
        "--explain", metavar="FILENAME",
        help="[XAI] Print Modularity Delta (ΔQ) attribution for the given node.",
    )
    parser.add_argument(
        "--what-if", nargs=2, metavar=("SOURCE", "TARGET"),
        help="[XAI] Simulate removing edge SOURCE→TARGET and report A002 delta.",
        dest="what_if",
    )
    args = parser.parse_args()

    # ── Banner ───────────────────────────────────────────────────
    print()
    print(rule("═"))
    print(bold(f"  ARCHITECTURAL LINTER  ·  Microservice Readiness Audit".center(W)))
    print(dim(f"  Dissertation: Automated Refactoring of Monolithic Architectures".center(W)))
    print(rule("═"))

    # ── Load Inputs ──────────────────────────────────────────────
    errors = []
    if not os.path.exists(args.clusters):
        errors.append(f"clusters file '{args.clusters}' not found. Run architect.py first.")
    if not os.path.exists(args.edges):
        errors.append(f"edges file '{args.edges}' not found. Run mapper.py first.")

    if errors:
        for e in errors:
            print(f"\n{badge_fail('INPUT ERROR')}  {e}")
        print()
        sys.exit(1)

    with open(args.clusters, 'r') as f:
        cluster_map = json.load(f)

    df = pd.read_csv(args.edges)
    G = nx.from_pandas_edgelist(df, 'Source', 'Target', 'Weight', create_using=nx.DiGraph())

    print(f"\n  {dim('Loaded')} {bold(str(len(cluster_map)))} clustered nodes  ·  "
          f"{bold(str(len(G.nodes())))} graph nodes  ·  {bold(str(len(G.edges())))} directed edges")

    # ── XAI dispatch: skip standard audit when --explain / --what-if used ────
    if args.explain:
        explain_node_placement(G, cluster_map, args.explain)
        sys.exit(0)

    if args.what_if:
        source, target = args.what_if
        simulate_edge_removal(G, cluster_map, source, target)
        sys.exit(0)

    # ── Run Checks ───────────────────────────────────────────────
    results = {
        "A001": check_death_spiral(G),
        "A002": check_cohesion(G, cluster_map),
        "A003": check_modularity(G, cluster_map),
    }

    # ── Final Verdict ────────────────────────────────────────────
    print(f"\n{rule('═')}")
    print(bold("  AUDIT SUMMARY".center(W)))
    print(rule("═"))
    print()

    labels = {
        "A001": "Death Spiral Check    (Circular Dependencies)",
        "A002": "Cohesion Audit        (Boundary Integrity)",
        "A003": "Modularity Check      (Graph-Intrinsic Cluster Quality  Q score)",
    }

    all_pass = all(results.values())
    for code, passed in results.items():
        icon = green("  ✔  PASS") if passed else red("  ✖  FAIL")
        print(f"  [{code}]  {icon}   {dim(labels[code])}")

    print()
    print(rule())

    if all_pass:
        print(bold(green("  ✔  ALL CHECKS PASSED — Codebase is Extraction Ready".center(W))))
        print(dim("  Proceed to infrastructure scaffolding and API contract design.".center(W)))
    else:
        failed = [c for c, p in results.items() if not p]
        print(bold(red(f"  ✖  {len(failed)} CHECK(S) FAILED — Refactoring required before extraction".center(W))))
        print(dim(f"  Fix violations above (worst first), then re-run architect.py.".center(W)))

    print(rule("═"))
    print()

    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()