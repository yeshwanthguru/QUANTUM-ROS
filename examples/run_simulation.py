"""Run random waypoint instances through the planner and write a benchmark CSV.

Usage: python3 examples/run_simulation.py --out results/run.csv --latency 0.5 --queue parallel
"""

import argparse
import random
import sys
from pathlib import Path

# Make the repo root importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quantum_ros.backends.simulator import SimulatedBackend  # noqa: E402
from quantum_ros.benchmark import BenchmarkLog, Record
from quantum_ros.gate import Queue
from quantum_ros.planner import AsyncPlanner, LatencyMonitor
from quantum_ros.problem import Instance, cost_of, greedy, optimum, total_cost


def random_instance(n, rng):
    return Instance(tuple(tuple(round(rng.uniform(1, 10), 2) for _ in range(n)) for _ in range(n)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/run.csv")
    p.add_argument("--size", type=int, default=5)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--latency", type=float, default=0.5)
    p.add_argument("--batch", type=float, default=1.0)
    p.add_argument("--queue", choices=["parallel", "serial"], default="parallel")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    log = BenchmarkLog(args.out)
    queue = Queue(args.queue)

    for ep in range(args.episodes):
        inst = random_instance(args.size, rng)
        backend = SimulatedBackend(latency_s=args.latency, queue=args.queue, shots=128, seed=args.seed + ep)
        monitor = LatencyMonitor(initial_s=args.latency)
        planner = AsyncPlanner(backend, batch_duration_s=args.batch, queue=queue, monitor=monitor)

        now = ep * 100.0
        planner.request(inst, now=now)
        plan = planner.tick(now=now + args.latency)
        e = planner.results_log[-1] if planner.results_log else {}; print(ep, e.get("outcome"), e.get("samples"), e.get("best_cost"), e.get("fallback_cost"), flush=True)
        opt = optimum(inst)

        log.add(Record(
            time_s=now,
            mode=planner.decision.mode.value,
            lookahead=planner.decision.lookahead,
            plan_source=plan.source,
            plan_cost=plan.cost,
            greedy_cost=total_cost(inst, greedy(inst)),
            optimum_cost=cost_of(inst, opt),
            latency_s=args.latency,
            stall_s=planner.stall_s,
        ))

    log.write()
    print(f"wrote {len(log.rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
