"""Seeded batch benchmark: how often does the QAOA plan beat greedy, and by how much?

Same solver settings as the ROS 2 node (reps=1, shots=128, maxiter=40, seed=0, ideal Aer).
A quantum plan counts as applied only when it is valid and strictly cheaper than greedy,
the same rule the planner uses. Runs with no hardware and no QPU quota.

    python3 examples/bench_seeded_batch.py --count 100 --robots 3
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np

from quantum_ros.problem import Instance, greedy, is_valid, optimum, total_cost
from quantum_ros.qaoa import solve_qaoa

ROOT = Path(__file__).resolve().parents[1]


def make_instances(count: int, robots: int, seed: int):
    """Same generator as examples/robot_demo.py, with the robot count as a parameter."""
    import math

    rng = random.Random(seed)
    out = []
    for _ in range(count):
        rs = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(robots)]
        ws = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(robots)]
        out.append(Instance(tuple(tuple(math.dist(r, w) for w in ws) for r in rs)))
    return out


def bootstrap_ci(values, n_boot=10_000, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--robots", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default=str(ROOT / "results" / "batch_seeded"))
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    instances = make_instances(args.count, args.robots, args.seed)

    rows = []
    t_start = time.perf_counter()
    for i, inst in enumerate(instances):
        greedy_plan = greedy(inst)
        greedy_cost = total_cost(inst, greedy_plan)
        opt = optimum(inst, max_size=args.robots + 1)
        opt_cost = total_cost(inst, opt) if opt is not None else None

        t0 = time.perf_counter()
        res = solve_qaoa(inst, reps=1, shots=128, noisy=False, maxiter=40, seed=0)
        solve_s = time.perf_counter() - t0

        best = res.samples[0] if res.samples else None
        valid = best is not None and is_valid(inst, best)
        q_cost = total_cost(inst, best) if valid else None
        applied = valid and q_cost < greedy_cost - 1e-9
        final_cost = q_cost if applied else greedy_cost
        rows.append({
            "instance": i, "greedy_cost": greedy_cost, "optimum_cost": opt_cost,
            "quantum_valid": valid, "quantum_cost": q_cost, "applied": applied,
            "final_cost": final_cost, "solve_s": round(solve_s, 4),
        })

    elapsed = time.perf_counter() - t_start
    n = len(rows)
    applied_rows = [r for r in rows if r["applied"]]
    # Gain over greedy on every instance, 0 when the planner keeps greedy.
    gains = [r["greedy_cost"] - r["final_cost"] for r in rows]
    rel_gains = [(r["greedy_cost"] - r["final_cost"]) / r["greedy_cost"] for r in rows]
    comparable = [r for r in rows if r["optimum_cost"] is not None]
    at_opt = [r for r in comparable if abs(r["final_cost"] - r["optimum_cost"]) < 1e-6]
    greedy_opt = [r for r in comparable if abs(r["greedy_cost"] - r["optimum_cost"]) < 1e-6]

    summary = {
        "instances": n, "robots": args.robots, "seed": args.seed,
        "solver": {"reps": 1, "shots": 128, "maxiter": 40, "seed": 0, "noisy": False},
        "quantum_valid_fraction": round(sum(r["quantum_valid"] for r in rows) / n, 4),
        "applied_fraction": round(len(applied_rows) / n, 4),
        "applied_fraction_ci95": [round(x, 4) for x in bootstrap_ci(
            [1.0 if r["applied"] else 0.0 for r in rows])],
        "mean_relative_gain": round(statistics.mean(rel_gains), 5),
        "mean_relative_gain_ci95": [round(x, 5) for x in bootstrap_ci(rel_gains)],
        "greedy_optimal_fraction": round(len(greedy_opt) / len(comparable), 4) if comparable else None,
        "final_optimal_fraction": round(len(at_opt) / len(comparable), 4) if comparable else None,
        "median_solve_s": round(statistics.median(r["solve_s"] for r in rows), 4),
        "wall_s": round(elapsed, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "instances.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
