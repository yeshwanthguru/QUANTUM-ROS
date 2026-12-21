"""Pre-specified test: does the permutation QAOA beat the uniform random control on the final plan?

Primary endpoint: per-instance difference in approximation ratio, method minus random_best
(best of `shots` uniformly random permutations, same classical cost check).
Decision rule, fixed before the run: a method "beats random" only if the 95% bootstrap CI of the
mean difference lies entirely above 0. Optimiser budget, shots and depth are fixed below.
Fresh instances (seed 2026), not the instances used in the earlier benchmarks.

Usage: python3 examples/perm_vs_random.py --size 6 --instances 100
"""

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_perm import bootstrap_ci, random_instance  # noqa: E402
from quantum_ros.metrics import approximation_ratio  # noqa: E402
from quantum_ros.problem import greedy, optimum, total_cost  # noqa: E402
from quantum_ros.qaoa_perm import random_feasible_best, solve_perm_qaoa  # noqa: E402

SHOTS = 256
MAXITER = 60
SEED = 2026
DEPTHS = (1, 2, 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=6)
    p.add_argument("--instances", type=int, default=100)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--depths", type=int, nargs="+", default=list(DEPTHS))
    args = p.parse_args()
    seed = args.seed
    depths = args.depths

    rng = random.Random(seed)
    rows = {"random": [], "greedy": []}
    for d in depths:
        rows[f"perm_p{d}"] = []
    for k in range(args.instances):
        inst = random_instance(args.size, rng)
        opt_cost = total_cost(inst, optimum(inst))
        g_cost = total_cost(inst, greedy(inst))
        rows["greedy"].append(approximation_ratio(g_cost, opt_cost))
        best, _ = random_feasible_best(inst, shots=SHOTS, seed=seed + k)
        rows["random"].append(approximation_ratio(min(total_cost(inst, best), g_cost), opt_cost))
        for d in depths:
            res = solve_perm_qaoa(inst, layers=d, shots=SHOTS, maxiter=MAXITER, seed=seed + k)
            raw = total_cost(inst, res.samples[0])
            rows[f"perm_p{d}"].append(approximation_ratio(min(raw, g_cost), opt_cost))

    rand = np.array(rows["random"])
    print(f"size={args.size}, instances={args.instances}, seed={seed}, shots={SHOTS}, maxiter={MAXITER}")
    print(f"{'method':10s} {'mean ratio':>11s} {'diff vs random':>15s} {'95% CI':>22s} {'wilcoxon p':>11s} {'verdict':>10s}")
    for name in ["random", "greedy"] + [f"perm_p{d}" for d in depths]:
        r = np.array(rows[name])
        diff = r - rand
        lo, hi = bootstrap_ci(diff, seed=seed)
        try:
            pval = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        except ValueError:
            pval = float("nan")
        verdict = "beats" if lo > 0 else ("loses" if hi < 0 else "no diff")
        if name == "random":
            verdict = "-"
        print(f"{name:10s} {r.mean():11.4f} {diff.mean():+15.4f} {f'[{lo:+.4f}, {hi:+.4f}]':>22s} "
              f"{pval:11.4g} {verdict:>10s}")


if __name__ == "__main__":
    main()
