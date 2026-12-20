"""Paired benchmark: greedy vs standard QAOA vs XY-mixer QAOA, on random waypoint instances.

Each method's plan is applied with the planner's rule: a quantum plan is used only if it strictly
beats greedy. Statistics are paired per instance against greedy:
  - mean ratio and a 95% bootstrap CI of the mean difference (method - greedy)
  - Wilcoxon signed-rank p-value on the paired differences
  - fraction of instances where the applied plan is optimal

Usage:
  python3 examples/benchmark_xy.py --instances 30 --size 3 --out results/xy_n3
"""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quantum_ros.metrics import approximation_ratio  # noqa: E402
from quantum_ros.problem import Instance, greedy, optimum, total_cost  # noqa: E402
from quantum_ros.qaoa import solve_qaoa  # noqa: E402
from quantum_ros.qaoa_xy import solve_xy_qaoa  # noqa: E402

METHODS = [
    ("qaoa_std_p1", lambda inst, seed, shots, maxiter: solve_qaoa(inst, reps=1, shots=shots, maxiter=maxiter, seed=seed)),
    ("qaoa_xy_p1", lambda inst, seed, shots, maxiter: solve_xy_qaoa(inst, reps=1, shots=shots, maxiter=maxiter, seed=seed)),
    ("qaoa_xy_p2", lambda inst, seed, shots, maxiter: solve_xy_qaoa(inst, reps=2, shots=shots, maxiter=maxiter, seed=seed)),
]


def random_instance(n, rng):
    return Instance(tuple(tuple(round(rng.uniform(1, 10), 2) for _ in range(n)) for _ in range(n)))


def bootstrap_ci(values, reps=5000, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = rng.choice(arr, size=(reps, arr.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--instances", type=int, default=30)
    p.add_argument("--size", type=int, default=3)
    p.add_argument("--shots", type=int, default=256)
    p.add_argument("--maxiter", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/xy")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    greedy_ratio_list = []

    for k in range(args.instances):
        inst = random_instance(args.size, rng)
        opt = optimum(inst)
        opt_cost = total_cost(inst, opt)
        g = greedy(inst)
        g_cost = total_cost(inst, g)
        g_ratio = approximation_ratio(g_cost, opt_cost)
        greedy_ratio_list.append(g_ratio)
        rows.append(dict(instance=k, method="greedy", applied="greedy", ratio=g_ratio,
                         valid_fraction=None, optimal=g_cost <= opt_cost + 1e-9, sim_s=0.0))

        for name, fn in METHODS:
            t0 = time.perf_counter()
            res = fn(inst, args.seed + k, args.shots, args.maxiter)
            elapsed = time.perf_counter() - t0
            raw = res.samples[0] if res.samples else None
            raw_cost = total_cost(inst, raw) if raw is not None else None
            if raw is not None and raw_cost < g_cost - 1e-9:
                plan_cost, source = raw_cost, "quantum"
            else:
                plan_cost, source = g_cost, "greedy"
            ratio = approximation_ratio(plan_cost, opt_cost)
            rows.append(dict(instance=k, method=name, applied=source, ratio=ratio,
                             valid_fraction=round(res.valid_fraction, 4),
                             optimal=plan_cost <= opt_cost + 1e-9, sim_s=round(elapsed, 3)))
        print(f"instance {k:2d} greedy={g_ratio:.3f} " +
              " ".join(f"{r['method']}={r['ratio']:.3f}({r['valid_fraction']})"
                       for r in rows[-len(METHODS):]), flush=True)

    csv_path = out / "xy_benchmark.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nsize={args.size}, instances={args.instances}, greedy mean ratio={np.mean(greedy_ratio_list):.4f}")
    print(f"{'method':12s} {'mean':>7s} {'diff vs greedy':>15s} {'95% CI':>20s} {'wilcoxon p':>11s} "
          f"{'applied':>8s} {'optimal':>8s} {'valid':>7s}")
    summary = {}
    for name, _ in METHODS:
        sub = [r for r in rows if r["method"] == name]
        ratios = np.array([r["ratio"] for r in sub])
        diffs = ratios - np.array(greedy_ratio_list)
        lo, hi = bootstrap_ci(diffs, seed=args.seed)
        try:
            pval = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
        except ValueError:
            pval = float("nan")
        applied = np.mean([r["applied"] == "quantum" for r in sub])
        optimal = np.mean([r["optimal"] for r in sub])
        valid = np.mean([r["valid_fraction"] for r in sub])
        summary[name] = dict(mean=ratios.mean(), diff=diffs.mean(), lo=lo, hi=hi, p=pval,
                             applied=applied, optimal=optimal, valid=valid)
        print(f"{name:12s} {ratios.mean():7.4f} {diffs.mean():+15.4f} {f'[{lo:+.4f}, {hi:+.4f}]':>20s} "
              f"{pval:11.4f} {applied:8.0%} {optimal:8.0%} {valid:7.3f}")

    with (out / "summary.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["method", "mean_ratio", "diff_vs_greedy", "ci_low", "ci_high", "wilcoxon_p",
                         "applied_rate", "optimal_rate", "mean_valid_fraction"])
        for name, s in summary.items():
            writer.writerow([name, s["mean"], s["diff"], s["lo"], s["hi"], s["p"], s["applied"],
                             s["optimal"], s["valid"]])
    print(f"\nwrote {csv_path} and summary.csv to {out}/")


if __name__ == "__main__":
    main()
