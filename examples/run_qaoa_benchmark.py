"""Benchmark greedy vs QAOA (ideal, and optionally IBM-noise-calibrated) on random waypoint instances.

Writes:
  results/qaoa_benchmark.csv       one row per episode and method
  results/dashboard.png            approximation ratio, valid fraction, gain over greedy
  results/bloch_qubits.png         Bloch sphere per qubit after the ideal QAOA circuit

Noisy runs use FakeKingston through AerSimulator and are slow (about 2 minutes per
3-robot instance on this machine), so they are off by default. Enable with --noisy.

Usage:
  python3 examples/run_qaoa_benchmark.py --episodes 5 --size 3
  python3 examples/run_qaoa_benchmark.py --episodes 3 --size 3 --noisy
"""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quantum_ros.metrics import summarise  # noqa: E402
from quantum_ros.problem import Instance, greedy, optimum  # noqa: E402
from quantum_ros.qaoa import solve_qaoa  # noqa: E402
from quantum_ros.viz import plot_bloch_grid, plot_dashboard, qaoa_state  # noqa: E402


def random_instance(n, rng):
    return Instance(tuple(tuple(round(rng.uniform(1, 10), 2) for _ in range(n)) for _ in range(n)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--size", type=int, default=3)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--shots", type=int, default=128)
    p.add_argument("--maxiter", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noisy", action="store_true", help="also run the FakeKingston noisy simulator")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    last_ideal = None

    for ep in range(args.episodes):
        inst = random_instance(args.size, rng)
        opt = optimum(inst)
        g = greedy(inst)
        opt_cost = sum(inst.costs[r][w] for r, w in enumerate(opt))
        common = dict(instance=inst, optimum_plan=opt)

        m = summarise(plan=g, plan_source="greedy", greedy_plan=g, **common)
        rows.append(dict(episode=ep, label="greedy", approx_ratio=m.approx_ratio, valid_fraction=None,
                         gain_over_greedy=m.gain_over_greedy, p_optimal=None, plan_cost=m.plan_cost,
                         optimum_cost=opt_cost, raw_best_cost=None, applied="greedy", compute_s=0.0,
                         depth=None, evaluations=None, noisy=False))

        methods = [("qaoa_ideal", False)] + ([("qaoa_noisy", True)] if args.noisy else [])
        for label, noisy in methods:
            t0 = time.perf_counter()
            res = solve_qaoa(inst, reps=args.reps, shots=args.shots, noisy=noisy, maxiter=args.maxiter,
                             seed=args.seed + ep)
            elapsed = time.perf_counter() - t0
            # Same rule as the planner: apply the quantum plan only if it beats the greedy fallback.
            raw_best = res.samples[0] if res.samples else None
            raw_cost = sum(inst.costs[r][w] for r, w in enumerate(raw_best)) if raw_best else None
            greedy_cost = sum(inst.costs[r][w] for r, w in enumerate(g))
            if raw_best is not None and raw_cost < greedy_cost:
                plan, source = raw_best, "quantum"
            else:
                plan, source = g, "greedy"
            m = summarise(plan=plan, plan_source=source, greedy_plan=g, samples=res.samples,
                          valid_fraction=res.valid_fraction, **common)
            rows.append(dict(episode=ep, label=label, approx_ratio=m.approx_ratio,
                             valid_fraction=res.valid_fraction, gain_over_greedy=m.gain_over_greedy,
                             p_optimal=m.p_optimal, plan_cost=m.plan_cost, optimum_cost=opt_cost,
                             raw_best_cost=raw_cost, applied=source, compute_s=round(elapsed, 3),
                             depth=res.depth, evaluations=res.evaluations, noisy=noisy))
            print(f"ep {ep} {label:11s} ratio={m.approx_ratio:.3f} valid={res.valid_fraction:.2f} "
                  f"p_opt={m.p_optimal if m.p_optimal is not None else float('nan'):.2f} "
                  f"depth={res.depth} evals={res.evaluations} sim_s={elapsed:.1f}")
            if label == "qaoa_ideal" and last_ideal is None:
                last_ideal = (inst, res)

    csv_path = out / "qaoa_benchmark.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_dashboard(rows, out / "dashboard.png", title="QAOA vs greedy on random waypoint instances")
    if last_ideal is not None:
        inst, res = last_ideal
        state = qaoa_state(inst, res, reps=args.reps)
        plot_bloch_grid(state, out / "bloch_qubits.png", title="Qubit states after ideal QAOA")
    print(f"wrote {csv_path}, dashboard.png, bloch_qubits.png to {out}/")


if __name__ == "__main__":
    main()
