"""Compare every registered solver on the same seeded instances, against greedy.

A plan counts as applied when it is valid and strictly cheaper than greedy, the planner's rule.

    PYTHONPATH=. python3 examples/bench_solvers.py --count 300 --robots 3
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from examples.bench_seeded_batch import bootstrap_ci, make_instances
from quantum_ros.problem import greedy, is_valid, optimum, total_cost
from quantum_ros.solvers import available, get_solver

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--robots", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--solvers", nargs="*", default=None)
    p.add_argument("--out", default=str(ROOT / "results" / "solver_bench"))
    args = p.parse_args()

    names = args.solvers or available()
    names = [n for n in names if n != "greedy"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    instances = make_instances(args.count, args.robots, args.seed)

    greedy_cost, opt_cost = [], []
    for inst in instances:
        g = total_cost(inst, greedy(inst))
        greedy_cost.append(g)
        o = optimum(inst, max_size=args.robots + 1)
        opt_cost.append(total_cost(inst, o) if o is not None else None)

    report = {}
    for name in names:
        solver = get_solver(name)
        applied, rel_gain, at_opt, times, valid = [], [], [], [], []
        for k, inst in enumerate(instances):
            t0 = time.perf_counter()
            plan = solver.solve(inst, seed=0)
            times.append(time.perf_counter() - t0)
            ok = plan is not None and is_valid(inst, plan)
            c = total_cost(inst, plan) if ok else None
            valid.append(ok)
            use = ok and c < greedy_cost[k] - 1e-9
            final = c if use else greedy_cost[k]
            applied.append(1.0 if use else 0.0)
            rel_gain.append((greedy_cost[k] - final) / greedy_cost[k])
            if opt_cost[k] is not None:
                at_opt.append(1.0 if abs(final - opt_cost[k]) < 1e-6 else 0.0)
        report[name] = {
            "valid_fraction": round(sum(valid) / len(valid), 4),
            "applied_fraction": round(statistics.mean(applied), 4),
            "applied_ci95": [round(x, 4) for x in bootstrap_ci(applied)],
            "mean_relative_gain": round(statistics.mean(rel_gain), 5),
            "gain_ci95": [round(x, 5) for x in bootstrap_ci(rel_gain)],
            "optimal_fraction": round(statistics.mean(at_opt), 4) if at_opt else None,
            "median_solve_s": round(statistics.median(times), 4),
        }
        print(name, json.dumps(report[name]), flush=True)

    greedy_opt = [1.0 if abs(g - o) < 1e-6 else 0.0 for g, o in zip(greedy_cost, opt_cost)
                  if o is not None]
    summary = {"instances": len(instances), "robots": args.robots, "seed": args.seed,
               "greedy_optimal_fraction": round(statistics.mean(greedy_opt), 4),
               "solvers": report}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
