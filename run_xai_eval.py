"""
run_xai_eval.py — One-Click XAI Evaluation Master Script

Runs all 9 evaluation functions from evaluate_xai.py against a chosen
edges.csv / clusters.json pair and writes a human-readable report to
xai_evaluation_report.txt (and prints live to the terminal).

Usage:
    python run_xai_eval.py
    python run_xai_eval.py --edges path/to/edges.csv --clusters path/to/clusters.json
    python run_xai_eval.py --flat-dir path/to/flat_dir   # enables hub-labels + cf-verify
    python run_xai_eval.py --output my_report.txt
"""

import argparse
import io
import os
import sys
import textwrap
from contextlib import redirect_stdout
from datetime import datetime

# ── Ensure the pipeline directory is on the path ─────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import evaluate_xai as xai


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

DIVIDER  = "═" * 70
THIN_DIV = "─" * 70


def _section(title: str) -> str:
    pad = (70 - len(title) - 2) // 2
    return f"\n{DIVIDER}\n{'═' * pad} {title} {'═' * (70 - pad - len(title) - 2)}\n{DIVIDER}\n"


def _run(label: str, fn, *args, **kwargs):
    """
    Executes XAI evaluation functions and captures stdout for report aggregation.
    """
    buf = io.StringIO()
    result = None
    print(f"  → {label} ...", flush=True)
    try:
        with redirect_stdout(buf):
            result = fn(*args, **kwargs)
    except Exception as exc:
        buf.write(f"\n  [ERROR] {exc}\n")
    output = buf.getvalue()
    # Echo to terminal
    for line in output.splitlines():
        print("   ", line)
    return output, result


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="One-click XAI evaluation runner — writes a full report file.",
    )
    parser.add_argument("--edges",    default="edges.csv",
                        help="Path to edges.csv (default: edges.csv)")
    parser.add_argument("--clusters", default="clusters.json",
                        help="Path to clusters.json (default: clusters.json)")
    parser.add_argument("--flat-dir", default=None,
                        help="Path to flattened source directory "
                             "(enables hub-labels and cf-verify; optional)")
    parser.add_argument("--output",   default="xai_evaluation_report.txt",
                        help="Output report file (default: xai_evaluation_report.txt)")
    parser.add_argument("--n-runs",   type=int, default=10,
                        help="Number of Louvain seeds for stability test (default: 10)")
    args = parser.parse_args()

    # ── Validate inputs ──────────────────────────────────────────
    errors = []
    if not os.path.exists(args.edges):
        errors.append(f"edges file not found: {args.edges}")
    if not os.path.exists(args.clusters):
        errors.append(f"clusters file not found: {args.clusters}")
    if errors:
        for e in errors:
            print(f"[ERROR] {e}")
        print("\nHint: specify --edges and --clusters if they are not in the current directory.")
        sys.exit(1)

    flat_dir_available = args.flat_dir and os.path.isdir(args.flat_dir)

    # ── Report header ────────────────────────────────────────────
    report_lines: list[str] = []

    def _record(text: str):
        report_lines.append(text)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _record(DIVIDER)
    _record(f"  XAI EVALUATION REPORT")
    _record(f"  Generated : {timestamp}")
    _record(f"  edges     : {os.path.abspath(args.edges)}")
    _record(f"  clusters  : {os.path.abspath(args.clusters)}")
    _record(f"  flat-dir  : {os.path.abspath(args.flat_dir) if flat_dir_available else 'not provided (hub-labels & cf-verify skipped)'}")
    _record(DIVIDER)

    # ════════════════════════════════════════════════════════════
    # FEATURE 1 — HUB SUPPRESSION
    # ════════════════════════════════════════════════════════════
    print(_section("FEATURE 1  ·  HUB SUPPRESSION"), flush=True)
    _record(_section("FEATURE 1  ·  HUB SUPPRESSION"))

    # 1a — Suppression sensitivity
    out, result = _run("Hub suppression sensitivity (none / p95 / p99)",
                       xai.evaluate_hub_suppression, args.edges)
    _record("\n[1a] Suppression Sensitivity (Q and κ across suppression levels)\n")
    _record(out or "  (no output)")
    if result:
        for label, row in result.items():
            _record(f"  {label:8s}  Q={row['modularity_Q']:.4f}  κ={row['cohesion_kappa']:.2f}%"
                    f"  clusters={row['n_clusters']}  hubs_removed={row['hub_count']}")

    # 1b — Threshold sensitivity sweep
    out, result = _run(f"Threshold sensitivity sweep (0.80→0.99)",
                       xai.threshold_sensitivity, args.edges)
    _record("\n[1b] Threshold Sensitivity Sweep\n")
    _record(out or "  (no output)")

    # 1c — Hub label verification (needs flat_dir)
    _record("\n[1c] Hub Label Accuracy\n")
    if flat_dir_available:
        out, result = _run("Hub label plausibility check", xai.verify_hub_labels,
                           args.flat_dir, args.clusters)
        _record(out or "  (no output)")
    else:
        msg = "  SKIPPED — no --flat-dir provided."
        print(f"   {msg}")
        _record(msg)

    # ════════════════════════════════════════════════════════════
    # FEATURE 2 — GRAVITATIONAL PULL
    # ════════════════════════════════════════════════════════════
    print(_section("FEATURE 2  ·  GRAVITATIONAL PULL"), flush=True)
    _record(_section("FEATURE 2  ·  GRAVITATIONAL PULL"))

    # 2a — Fidelity
    out, result = _run("Gravitational pull fidelity",
                       xai.evaluate_gravitational_fidelity, args.edges, args.clusters)
    _record("\n[2a] Fidelity — explanation vs. actual assignment\n")
    _record(out or "  (no output)")
    if result and result.get("fidelity") is not None:
        _record(f"  Fidelity score : {result['fidelity']:.2f}%  "
                f"({result['agreed']}/{result['total']} nodes agree)")
        if result["disagreements"]:
            _record(f"  Disagreeing nodes ({len(result['disagreements'])}):")
            for d in result["disagreements"][:10]:
                _record(f"    {d['node']:<40} assigned={d['assigned']}  "
                        f"dominant_grav={d['dominant_grav']}")

    # 2b — Perturbation
    out, result = _run("Perturbation fidelity (decisive-edge removal)",
                       xai.evaluate_perturbation_fidelity, args.edges, args.clusters)
    _record("\n[2b] Perturbation Fidelity — decisive-edge removal\n")
    _record(out or "  (no output)")
    if result and result.get("proportion_moved") is not None:
        _record(f"  Proportion moved : {result['proportion_moved']:.2f}%  "
                f"({len(result['moved_nodes'])} / {result['tested']} nodes)")

    # 2c — Stability
    out, result = _run(f"Explanation stability ({args.n_runs} random seeds)",
                       xai.evaluate_explanation_stability,
                       args.edges, args.clusters, n_runs=args.n_runs)
    _record(f"\n[2c] Explanation Stability ({args.n_runs} seeds)\n")
    _record(out or "  (no output)")
    if result:
        _record(f"  Stable nodes   : {len(result['stable_nodes'])}")
        _record(f"  Unstable nodes : {len(result['unstable_nodes'])}")
        if result["unstable_nodes"]:
            _record("  Unstable (std > 0.1):")
            for n in result["unstable_nodes"]:
                _record(f"    {n['node']:<40} mean={n['mean']:.4f}  std={n['std']:.4f}")

    # ════════════════════════════════════════════════════════════
    # FEATURE 3 — COUNTERFACTUAL SIMULATOR
    # ════════════════════════════════════════════════════════════
    print(_section("FEATURE 3  ·  COUNTERFACTUAL SIMULATOR"), flush=True)
    _record(_section("FEATURE 3  ·  COUNTERFACTUAL SIMULATOR"))

    # 3a — Sweep
    out, sweep_result = _run("Counterfactual sweep (all cross-boundary edges)",
                             xai.sweep_counterfactuals, args.edges, args.clusters)
    _record("\n[3a] Counterfactual Sweep\n")
    _record(out or "  (no output)")
    if sweep_result:
        _record(f"  Total cross-boundary : {sweep_result['total_cross_boundary']}")
        _record(f"  FLIP DETECTED        : {sweep_result['flips']}")
        _record(f"  REGRESSION           : {sweep_result['regressions']}")
        _record(f"  NO FLIP              : {sweep_result['no_flips']}")
        if sweep_result["flip_edges"]:
            _record("  Top FLIP edges (by Δκ):")
            for e in sweep_result["flip_edges"][:10]:
                _record(f"    {e['source']:<30} → {e['target']:<30}  "
                        f"Δκ={e['delta']:+.4f}  "
                        f"({e['before']:.2f}% → {e['after']:.2f}%)")

    # 3b — Minimum flip set
    out, result = _run("Minimum flip set (greedy)", xai.find_minimum_flip_set,
                       args.edges, args.clusters)
    _record("\n[3b] Minimum Flip Set (greedy)\n")
    _record(out or "  (no output)")
    if result:
        _record(f"  Final κ        : {result['final_kappa']:.2f}%")
        _record(f"  A002 now passes: {result['a002_now_passes']}")
        _record(f"  Edges removed  : {len(result['edges_removed'])}")
        for e in result["edges_removed"]:
            _record(f"    Step {e['step']}: {e['source']} → {e['target']}  κ={e['kappa_after']:.2f}%")

    # 3c — Correctness verification (needs flat_dir + FLIP edges)
    _record("\n[3c] Flip Correctness Verification (end-to-end pipeline replay)\n")
    has_flips = sweep_result and sweep_result.get("flips", 0) > 0
    if flat_dir_available and has_flips:
        out, result = _run("Flip correctness verification (pipeline replay)",
                           xai.verify_flip_correctness,
                           args.flat_dir, args.edges, args.clusters)
        _record(out or "  (no output)")
        if result:
            for edge_key, correct in result.items():
                status = "✔ CORRECT" if correct else ("✖ INCORRECT" if correct is False else "N/A")
                _record(f"  {edge_key:<50}  {status}")
    elif not flat_dir_available:
        msg = "  SKIPPED — no --flat-dir provided."
        print(f"   {msg}")
        _record(msg)
    else:
        msg = "  SKIPPED — no FLIP edges were detected in the sweep."
        print(f"   {msg}")
        _record(msg)

    # ════════════════════════════════════════════════════════════
    # SUMMARY
    # ════════════════════════════════════════════════════════════
    _record(f"\n{DIVIDER}\n  EVALUATION COMPLETE  ·  {timestamp}\n{DIVIDER}\n")

    # ── Write report ─────────────────────────────────────────────
    report_text = "\n".join(report_lines)
    with open(args.output, "w", encoding="utf-8") as f:
        # Clean ANSI escape sequences (Regex from Implementation §Orchestration)
        import re
        clean = re.sub(r"\x1b\[[0-9;]*m", "", report_text)
        f.write(clean)

    print(f"\n{'═'*70}")
    print(f"  Report written → {os.path.abspath(args.output)}")
    print(f"{'═'*70}\n")


if __name__ == "__main__":
    main()
