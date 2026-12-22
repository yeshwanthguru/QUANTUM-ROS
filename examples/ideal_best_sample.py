from robot_demo import make_scenario
from quantum_ros.problem import greedy, total_cost
from quantum_ros.qaoa import solve_qaoa

scenario = make_scenario(2, 5)
for i, (_, _, inst) in enumerate(scenario):
    g = total_cost(inst, greedy(inst))
    res = solve_qaoa(inst, reps=1, shots=1024, noisy=False)
    if not res.samples:
        print(f"request {i}  no valid samples")
        continue
    best = total_cost(inst, res.samples[0])
    print(f"request {i}  greedy {g:.6f}  best valid sample {best:.6f}  "
          f"beats_greedy={best < g - 1e-9}")
