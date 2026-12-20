"""Sweep the QUBO penalty weight and QAOA depth on ideal Aer, over random waypoint instances.

Question: how does the penalty weight change the fraction of valid one-hot samples, and does a
valid sample then beat greedy? Each row is one (instance, penalty multiplier, depth) run.
Plans are applied with the planner's rule: quantum only if it strictly beats greedy.

Usage:
  python3 examples/sweep_penalty.py --episodes 20 --size 3 --out results/sweep
"""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quantum_ros.metrics import summarise  # noqa: E402
from quantum_ros.problem import Instance, greedy, optimum, total_cost  # noqa: E402
from quantum_ros.qaoa import solve_qaoa  # noqa: E402


def random_instance(n, rng):
    return Instance(tuple(tuple(round(rng.uniform(1, 10), 2) for _ in range(n)) for _ in range(n)))


def base_penalty(inst: Instance) -> float:
    spread = max(max(r) for r in inst.costs) - min(min(r) for r in inst.costs)
    return spread + 1.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--size", type=int, default=3)
    p.add_argument("--multipliers", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2])
    p.add_argument("--shots", type=int, default=256)
    p.add_argument("--maxiter", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/sweep")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []

    for ep in range(args.episodes):
        inst = random_instance(args.size, rng)
        opt = optimum(inst)
        g = greedy(inst)
        opt_cost = total_cost(inst, opt)
        greedy_cost = total_cost(inst, g)
        base = base_penalty(inst)

        for depth in args.depths:
            for mult in args.multipliers:
                t0 = time.perf_counter()
                res = solve_qaoa(inst, reps=depth, shots=args.shots, noisy=False, maxiter=args.maxiter,
                                 seed=args.seed + ep, penalty=mult * base)
                elapsed = time.perf_counter() - t0
                raw_cost = total_cost(inst, res.samples[0]) if res.samples else None
                if raw_cost is not None and raw_cost < greedy_cost:
                    plan, source = res.samples[0], "quantum"
                else:
                    plan, source = g, "greedy"
                m = summarise(inst, plan=plan, plan_source=source, greedy_plan=g, optimum_plan=opt,
                              samples=res.samples, valid_fraction=res.valid_fraction)
                rows.append(dict(episode=ep, depth=depth, penalty_mult=mult, penalty=round(mult * base, 3),
                                 valid_fraction=round(res.valid_fraction, 4),
                                 p_optimal=None if m.p_optimal is None else round(m.p_optimal, 4),
                                 raw_best_cost=raw_cost, applied=source,
                                 approx_ratio=round(m.approx_ratio, 4), greedy_ratio=round(opt_cost / greedy_cost, 4),
                                 sim_s=round(elapsed, 3), evaluations=res.evaluations))
                print(f"ep {ep:2d} p={depth} mult={mult:<4} valid={res.valid_fraction:.3f} "
                      f"applied={source:7s} ratio={m.approx_ratio:.3f} sim_s={elapsed:.1f}", flush=True)

    csv_path = out / "penalty_sweep.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nsummary (mean over episodes)")
    print(f"{'depth':>5} {'mult':>5} {'valid':>7} {'applied%':>9} {'ratio':>7} {'sim_s':>7}")
    keys = sorted({(r['depth'], r['penalty_mult']) for r in rows})
    for depth, mult in keys:
        sub = [r for r in rows if r["depth"] == depth and r["penalty_mult"] == mult]
        valid = sum(r["valid_fraction"] for r in sub) / len(sub)
        applied = 100 * sum(1 for r in sub if r["applied"] == "quantum") / len(sub)
        ratio = sum(r["approx_ratio"] for r in sub) / len(sub)
        sim = sum(r["sim_s"] for r in sub) / len(sub)
        print(f"{depth:>5} {mult:>5} {valid:>7.3f} {applied:>8.0f}% {ratio:>7.3f} {sim:>7.2f}")
    print(f"\nwrote {csv_path}")


if __name__ == "__main__":
    main()
