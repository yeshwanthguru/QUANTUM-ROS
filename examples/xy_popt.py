"""Single-shot optimum probability for the XY-mixer QAOA, against the uniform control.

Same instances, seed and optimiser as benchmark_xy.py. For each instance the XY QAOA is optimised,
then the exact statevector gives the probability of measuring an optimal assignment in one shot,
and the probability of a row-and-column-valid assignment (valid_fraction, exact, no shots).

Only feasible for small sizes: the statevector has 2^(n*n) amplitudes (n=4 is 65,536).

Usage:
  python3 examples/xy_popt.py --instances 30 --size 3 --out results/xy_popt_n3
"""

import argparse
import csv
import math
import random
import sys
from pathlib import Path

import numpy as np
from qiskit.quantum_info import Statevector
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quantum_ros.problem import Instance, optimum, total_cost  # noqa: E402
from quantum_ros.qaoa_xy import build_xy_ansatz, solve_xy_qaoa  # noqa: E402
from quantum_ros.qubo import bits_from_bitstring, decode  # noqa: E402


def random_instance(n, rng):
    return Instance(tuple(tuple(round(rng.uniform(1, 10), 2) for _ in range(n)) for _ in range(n)))


def uniform_p_opt(instance):
    n = instance.size
    import itertools
    costs = [total_cost(instance, p) for p in itertools.permutations(range(n))]
    return float(np.mean(np.array(costs) <= min(costs) + 1e-9))


def xy_popt(instance, reps, seed, maxiter):
    n = instance.size
    res = solve_xy_qaoa(instance, reps=reps, shots=256, maxiter=maxiter, seed=seed)
    qc, _, gammas, betas = build_xy_ansatz(instance, reps)
    mapping = dict(zip(gammas + betas, res.params))
    probs = Statevector(qc.assign_parameters(mapping).decompose(reps=3)).probabilities_dict()
    best = min(total_cost(instance, p) for p in _all_perms(n))
    p_opt, p_valid = 0.0, 0.0
    for bitstring, p in probs.items():
        a = decode(bits_from_bitstring(bitstring, n * n), n)
        if a is not None:
            p_valid += p
            if total_cost(instance, a) <= best + 1e-9:
                p_opt += p
    return p_opt, p_valid


def _all_perms(n):
    import itertools
    return itertools.permutations(range(n))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--instances", type=int, default=30)
    p.add_argument("--size", type=int, default=3)
    p.add_argument("--maxiter", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/xy_popt")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    for k in range(args.instances):
        inst = random_instance(args.size, rng)
        u = uniform_p_opt(inst)
        row = dict(instance=k, uniform_p_opt=u)
        for reps in (1, 2):
            p_opt, p_valid = xy_popt(inst, reps, args.seed + k, args.maxiter)
            row[f"xy_p{reps}_p_opt"] = p_opt
            row[f"xy_p{reps}_valid"] = p_valid
        rows.append(row)
        print(f"instance {k:2d} uniform={u:.4f} xy_p1={row['xy_p1_p_opt']:.4f} "
              f"xy_p2={row['xy_p2_p_opt']:.4f} valid_p1={row['xy_p1_valid']:.3f}", flush=True)

    with (out / "xy_popt.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    u = np.array([r["uniform_p_opt"] for r in rows])
    print(f"\nsize={args.size}, instances={args.instances}, uniform p_opt mean={u.mean():.4f}")
    for reps in (1, 2):
        x = np.array([r[f"xy_p{reps}_p_opt"] for r in rows])
        v = np.array([r[f"xy_p{reps}_valid"] for r in rows])
        d = x - u
        try:
            pval = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        except ValueError:
            pval = float("nan")
        print(f"xy_p{reps}: mean p_opt={x.mean():.4f}  ratio to uniform={x.mean() / u.mean():.2f}  "
              f"paired diff={d.mean():+.4f}  wilcoxon p={pval:.4g}  valid mass={v.mean():.3f}")
    print(f"\nwrote {out}/xy_popt.csv")


if __name__ == "__main__":
    main()
