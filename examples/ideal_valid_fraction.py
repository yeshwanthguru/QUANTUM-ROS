"""Regenerate the five bridge-run instances, check them against the bridge reference
costs, then run the noise-free penalty QAOA on each."""

from robot_demo import make_scenario  # same generator the bridge run used
from quantum_ros.problem import greedy, optimum, total_cost
from quantum_ros.qaoa import solve_qaoa

SEED = 2  # bridge default
N_REQUESTS = 5

# Reference values from the bridge run
REF_GREEDY = [14.773377, 19.099992, 7.19019, 12.088076, 9.907364]
REF_OPT = [14.773377, 18.373727, 7.19019, 11.021762, 6.771914]

scenario = make_scenario(SEED, N_REQUESTS)

for i, (_, _, inst) in enumerate(scenario):
    g = total_cost(inst, greedy(inst))
    o = total_cost(inst, optimum(inst))
    ok = abs(g - REF_GREEDY[i]) < 1e-5 and abs(o - REF_OPT[i]) < 1e-5
    print(f"request {i}  greedy {g:.6f} (bridge {REF_GREEDY[i]:.6f})  "
          f"optimum {o:.6f} (bridge {REF_OPT[i]:.6f})  reproduced={ok}")

    # reps=1 and 1024 shots match the hardware runs
    res = solve_qaoa(inst, reps=1, shots=1024, noisy=False)
    print(f"  ideal valid fraction {res.valid_fraction:.3f}  "
          f"valid samples {len(res.samples)}  best expectation {res.best_expectation:.4f}")
