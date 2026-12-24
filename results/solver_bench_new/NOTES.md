# New solver benchmark (local, no hardware)

Script: `run_bench.py`. Results: `summary.json`. Ground truth: brute-force optimum over all permutations.

- Classical and QUBO solvers: 4 robots, 20 seeded instances (seeds 0-19, costs uniform in [0, 10]).
- QAOA: 3 robots, 20 seeded instances, reps=1, shots=512, maxiter=60, ideal statevector.
  Warm start = greedy plan, eps=0.25.
- `valid` for QAOA means at least one valid sample was returned (not the fraction of valid shots).
- `optimal` is the best returned plan hitting the optimum within 1e-9.
- The D-Wave row uses the local dwave-neal SimulatedAnnealingSampler, not D-Wave hardware.

Caveat: with 20 instances, warm-started QAOA (11/20 optimal) vs cold (8/20) is a difference of three
instances. It is not a significant result. A claim would need more instances and a paired test.
