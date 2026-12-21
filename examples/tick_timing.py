"""Planner cost per control cycle, against the 20 Hz budget (50 ms per tick).

Measures request() (greedy fallback + job submit) and tick() (poll and apply) on the simulated
backend, for several fleet sizes. This is the planner's own CPU time, not the ROS executor's.

Usage: python3 examples/tick_timing.py
"""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quantum_ros.backends.simulator import SimulatedBackend  # noqa: E402
from quantum_ros.gate import Queue  # noqa: E402
from quantum_ros.planner import AsyncPlanner  # noqa: E402
from quantum_ros.problem import Instance  # noqa: E402

BUDGET_MS = 50.0


def main(trials=200):
    rng = random.Random(0)
    print(f"{'robots':>6s} {'request p99 ms':>15s} {'tick median ms':>15s} {'tick p99 ms':>12s} {'within 20 Hz':>13s}")
    for n in (3, 4, 6, 8):
        req, tick = [], []
        for k in range(trials):
            inst = Instance(tuple(tuple(rng.uniform(1, 10) for _ in range(n)) for _ in range(n)))
            planner = AsyncPlanner(SimulatedBackend(latency_s=0.2, queue="parallel"), batch_duration_s=1.0,
                                   queue=Queue.PARALLEL)
            t0 = time.perf_counter()
            planner.request(inst, now=0.0)
            req.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            planner.tick(now=0.1)
            tick.append((time.perf_counter() - t0) * 1e3)
        req.sort()
        tick.sort()
        p99_req = req[int(0.99 * len(req)) - 1]
        p99_tick = tick[int(0.99 * len(tick)) - 1]
        ok = max(p99_req, p99_tick) < BUDGET_MS
        print(f"{n:6d} {p99_req:15.3f} {statistics.median(tick):15.3f} {p99_tick:12.3f} {str(ok):>13s}")


if __name__ == "__main__":
    main()
