import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from quantum_ros.backends.simulator import SimulatedBackend
from quantum_ros.gate import Queue
from quantum_ros.planner import AsyncPlanner, LatencyMonitor
from run_simulation import random_instance

LATENCY, BATCH, REQUESTS, SPACING = 0.5, 2.0, 20, 0.2

rng = random.Random(2)
instances = [random_instance(3, rng) for _ in range(REQUESTS)]

for q in ["parallel", "serial"]:
    backend = SimulatedBackend(latency_s=LATENCY, queue=q, shots=128, seed=2)
    planner = AsyncPlanner(backend, batch_duration_s=BATCH, queue=Queue(q),
                           monitor=LatencyMonitor(initial_s=LATENCY))
    for k, inst in enumerate(instances):
        now = k * SPACING
        planner.request(inst, now=now)
        planner.tick(now=now + LATENCY)
    planner.tick(now=REQUESTS * SPACING + 100.0)
    rows = planner.results_log
    waits = [e["returned_at"] - e["submitted_at"] for e in rows]
    missed = sum(1 for e in rows if e["returned_at"] > e["deadline"])
    print(f"{q}: returned {len(rows)}, missed deadline {missed}, "
          f"mean wait {sum(waits)/len(waits):.2f} s, max wait {max(waits):.2f} s")
