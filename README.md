# QUANTUM-ROS

Latency-aware quantum planning for robot control loops, with a classical fallback.

The planner runs a classical fallback every control cycle. A quantum plan replaces it only when it arrives before its deadline and beats the fallback's cost. The gate decides whether a quantum call is allowed at all, using the decision rule from the paper *When does a quantum planner pay off in a robot control loop?*

## Status

- Core logic (gate, problem, planner, benchmark log): implemented and tested with pytest, 27 tests passing.
- Simulator backend: implemented. It is a random-sampling stand-in, not QAOA. No cloud calls yet.
- ROS 2 node (`quantum_ros/node.py`): written but **not run**. There is no ROS 2 install in the development environment, so it needs a test on a machine with ROS 2 Jazzy.
- IBM Quantum backend: not started. It will implement the same `QuantumBackend` interface.

## Layout

```
quantum_ros/
  gate.py        decision rule: blocking, async with lookahead, or skip
  problem.py     waypoint assignment: instance, greedy fallback, exact optimum
  planner.py     AsyncPlanner: fallback every tick, quantum plan when it arrives in time
  benchmark.py   CSV log of every decision, for comparing against baselines
  backends/      QuantumBackend interface and SimulatedBackend
  node.py        ROS 2 wrapper (untested here)
tests/           pytest suite
examples/        run_simulation.py writes a benchmark CSV
```

## Run the tests

```
python3 -m pytest -q
```

## Run a simulation

```
python3 examples/run_simulation.py --out results/run.csv --latency 0.5 --queue parallel
```

## Decision rule (from the paper, Section 5.15)

- L / T at most 0.15: blocking is allowed.
- Otherwise: asynchronous, with lookahead depth D = ceil(L / T).
- Serial queue with L >= T: skip the quantum call.
- With no latency measurements yet: asynchronous only, never blocking.

Here L is the round-trip latency of the QPU service and T is the duration of one batch of robot motion.
