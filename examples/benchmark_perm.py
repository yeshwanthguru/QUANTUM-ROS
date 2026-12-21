"""Paired benchmark for the permutation-subspace QAOA (row and column feasible by construction).

Same instance generator, seed and protocol as benchmark_xy.py, so instances and greedy/optimum are
identical and the results can be compared with the XY tables directly.

Two controls are reported because best-of-shots saturates on small instances:
  - random_best: best of `shots` uniformly random permutations (no quantum part at all)
  - p_opt: exact single-shot probability of sampling an optimal permutation. Uniform is 1/n!.

Usage:
  python3 examples/benchmark_perm.py --instances 30 --size 4 --out results/perm_n4
"""

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quantum_ros.metrics import approximation_ratio  # noqa: E402
from quantum_ros.problem import Instance, greedy, optimum, total_cost  # noqa: E402
from quantum_ros.qaoa_perm import random_feasible_best, solve_perm_qaoa  # noqa: E402

METHODS = [
    ("perm_p1", 1),
    ("perm_p2", 2),
    ("perm_p3", 3),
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
    p.add_argument("--out", default="results/perm")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows, greedy_ratios, uniform_p = [], [], []

    for k in range(args.instances):
        inst = random_instance(args.size, rng)
        opt = optimum(inst)
        opt_cost = total_cost(inst, opt)
        g_cost = total_cost(inst, greedy(inst))
        g_ratio = approximation_ratio(g_cost, opt_cost)
        greedy_ratios.append(g_ratio)
        rows.append(dict(instance=k, method="greedy", applied="greedy", ratio=g_ratio,
                         valid_fraction=None, optimal=g_cost <= opt_cost + 1e-9, p_optimal=None,
                         sim_s=0.0))

        def plan_row(name, raw_cost, valid, p_opt, sim_s):
            if raw_cost < g_cost - 1e-9:
                plan_cost, source = raw_cost, "quantum"
            else:
                plan_cost, source = g_cost, "greedy"
            ratio = approximation_ratio(plan_cost, opt_cost)
            rows.append(dict(instance=k, method=name, applied=source, ratio=ratio,
                             valid_fraction=valid, optimal=plan_cost <= opt_cost + 1e-9,
                             p_optimal=p_opt, sim_s=round(sim_s, 3)))
            return ratio

        best, p_uni = random_feasible_best(inst, shots=args.shots, seed=args.seed + k)
        uniform_p.append(p_uni)
        line = [f"instance {k:2d} greedy={g_ratio:.3f}",
                f"random_best={plan_row('random_best', total_cost(inst, best), 1.0, p_uni, 0.0):.3f}"]

        for name, layers in METHODS:
            t0 = time.perf_counter()
            res = solve_perm_qaoa(inst, layers=layers, shots=args.shots, maxiter=args.maxiter,
                                  seed=args.seed + k)
            elapsed = time.perf_counter() - t0
            ratio = plan_row(name, total_cost(inst, res.samples[0]), res.valid_fraction,
                             res.p_optimal, elapsed)
            line.append(f"{name}={ratio:.3f}")
        print(" ".join(line), flush=True)

    csv_path = out / "perm_benchmark.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    names = ["random_best"] + [name for name, _ in METHODS]
    print(f"\nsize={args.size}, instances={args.instances}, greedy mean ratio={np.mean(greedy_ratios):.4f}, "
          f"uniform single-shot p_opt={np.mean(uniform_p):.4f} (fraction of the {math.factorial(args.size)} permutations that are optimal)")
    print(f"{'method':12s} {'mean':>7s} {'diff vs greedy':>15s} {'95% CI':>20s} {'wilcoxon p':>11s} "
          f"{'applied':>8s} {'optimal':>8s} {'p_opt':>7s}")
    summary = {}
    for name in names:
        sub = [r for r in rows if r["method"] == name]
        ratios = np.array([r["ratio"] for r in sub])
        diffs = ratios - np.array(greedy_ratios)
        lo, hi = bootstrap_ci(diffs, seed=args.seed)
        try:
            pval = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
        except ValueError:
            pval = float("nan")
        applied = np.mean([r["applied"] == "quantum" for r in sub])
        optimal = np.mean([r["optimal"] for r in sub])
        p_opt = np.mean([r["p_optimal"] if r["p_optimal"] is not None else np.nan for r in sub]) \
            if name != "random_best" else np.mean(uniform_p)
        summary[name] = dict(mean=ratios.mean(), diff=diffs.mean(), lo=lo, hi=hi, p=pval,
                             applied=applied, optimal=optimal, p_opt=p_opt)
        print(f"{name:12s} {ratios.mean():7.4f} {diffs.mean():+15.4f} {f'[{lo:+.4f}, {hi:+.4f}]':>20s} "
              f"{pval:11.4f} {applied:8.0%} {optimal:8.0%} {p_opt:7.4f}")

    with (out / "summary.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["method", "mean_ratio", "diff_vs_greedy", "ci_low", "ci_high", "wilcoxon_p",
                         "applied_rate", "optimal_rate", "mean_p_optimal"])
        for name, s in summary.items():
            writer.writerow([name, s["mean"], s["diff"], s["lo"], s["hi"], s["p"], s["applied"],
                             s["optimal"], s["p_opt"]])
    print(f"\nwrote {csv_path} and summary.csv to {out}/")


if __name__ == "__main__":
    main()
