"""Print the robot scenario results: which plan the robots acted on, and how close to optimal.

Run:  python3 examples/robot_report.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from test_robot_scenario import _run, _scenario_instances  # noqa: E402

from quantum_ros.backends.simulator import SimulatedBackend  # noqa: E402
from quantum_ros.problem import greedy, optimum, total_cost  # noqa: E402


def report(name: str, latency_s: float, seed: int) -> None:
    instances = list(_scenario_instances(seed=seed, count=5))
    backend = SimulatedBackend(latency_s=latency_s, shots=128, seed=seed)
    ticks = 0
    applied = {"greedy": 0, "quantum": 0}
    gap_to_opt = []
    greedy_gap = []
    for _, plan, inst in _run(backend, instances):
        ticks += 1
        applied[plan.source] += 1
        best = total_cost(inst, optimum(inst))
        gap_to_opt.append(plan.cost - best)
        greedy_gap.append(total_cost(inst, greedy(inst)) - best)
    print(f"{name} (latency {latency_s:.1f} s)")
    print(f"  ticks run:            {ticks}")
    print(f"  plans acted on:       greedy {applied['greedy']}, quantum {applied['quantum']}")
    print(f"  mean cost over optimum, robots: {sum(gap_to_opt)/len(gap_to_opt):.4f}")
    print(f"  mean cost over optimum, greedy: {sum(greedy_gap)/len(greedy_gap):.4f}")
    print()


if __name__ == "__main__":
    report("fast backend", latency_s=0.3, seed=2)
    report("slow backend", latency_s=5.0, seed=3)
