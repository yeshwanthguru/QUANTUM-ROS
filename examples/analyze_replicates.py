"""Summarise replicate bridge runs and IBM job latency in one report.

    python3 examples/analyze_replicates.py --since 2026-12-22T00:00:00+05:30 --ibm --window 15
"""

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


def parse_ts(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def secs(a, b):
    if a is None or b is None:
        return None
    return (b - a).total_seconds()


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    return s[int(p * (len(s) - 1))]


def fmt(x):
    return f"{x:.1f}" if x is not None else "n/a"


def replicate_report(runs):
    print(f"{'run':22s} {'better':>6s} {'late':>5s}  improved (request, first_better_s)")
    improved_runs = 0
    for run in runs:
        summary = json.loads((run / "summary.json").read_text())
        log_path = run / "planner_log.json"
        planner = json.loads(log_path.read_text()) if log_path.exists() else None

        improved = [
            (r["request"], r["first_better_than_greedy_s"])
            for r in summary["per_request"]
            if r["first_better_than_greedy_s"] is not None
        ]
        late = len(planner["late_results"]) if planner else "n/a"
        if improved:
            improved_runs += 1
        print(f"{run.name:22s} {summary['assignments_better_than_greedy']:>6} {str(late):>5s}  {improved}")

    print(f"\nruns with at least one planner-applied improvement: {improved_runs}/{len(runs)}")

    # Print the results_log schema once, so the next step knows which fields exist.
    for run in runs:
        log_path = run / "planner_log.json"
        if log_path.exists():
            entries = json.loads(log_path.read_text())["results_log"]
            if entries:
                print(f"\nresults_log fields ({run.name}): {sorted(entries[0].keys())}")
                for key in ("reason", "status", "outcome", "applied"):
                    if key in entries[0]:
                        print(f"  {key}: {Counter(str(e.get(key)) for e in entries)}")
                break


def latency_report(since, window):
    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService()
    rows = []
    for job in service.jobs(limit=200, created_after=since, descending=False):
        ts = (job.metrics().get("timestamps") or {})
        c, r, f = parse_ts(ts.get("created")), parse_ts(ts.get("running")), parse_ts(ts.get("finished"))
        total = secs(c, f)
        rows.append((job.job_id(), job.backend().name, secs(c, r), secs(r, f), total))

    totals = [t for *_, t in rows if t is not None]
    queues = [q for _, _, q, _, _ in rows if q is not None]
    print(f"\nIBM jobs since {since.isoformat()}: {len(rows)}")
    print(f"  queue (s):    median {fmt(pct(queues, 0.5))}  p90 {fmt(pct(queues, 0.9))}  max {fmt(pct(queues, 1.0))}")
    print(f"  total (s):    median {fmt(pct(totals, 0.5))}  p90 {fmt(pct(totals, 0.9))}  max {fmt(pct(totals, 1.0))}")
    if totals:
        late = sum(1 for t in totals if t > window)
        print(f"  over {window:.0f} s window: {late}/{len(totals)} ({late / len(totals):.0%})")
        print("  (approximation: total job time against the window, not the planner's own deadline)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", required=True, help="ISO timestamp with timezone")
    ap.add_argument("--ibm", action="store_true", help="also query IBM job latency")
    ap.add_argument("--window", type=float, default=15.0, help="deadline window in seconds")
    args = ap.parse_args()

    runs = sorted(Path("results").glob("replicate_launch_*"))
    if not runs:
        raise SystemExit("no results/replicate_launch_* directories found")
    replicate_report(runs)
    if args.ibm:
        latency_report(datetime.fromisoformat(args.since), args.window)


if __name__ == "__main__":
    main()
