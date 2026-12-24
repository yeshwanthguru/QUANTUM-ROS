# QUANTUM-ROS

Latency-aware quantum planning for robot control loops, with a classical fallback.

The planner runs a classical fallback every control cycle. A quantum plan replaces it only when it arrives before its deadline and beats the fallback's cost. A gate decides whether a quantum call is allowed at all, using the decision rule from the paper *When does a quantum planner pay off in a robot control loop?*

## Status

| Part | State |
|---|---|
| Latency gate, planner, benchmark log | Implemented, tested |
| QUBO encoding and Ising conversion | Implemented, tested (energies match for every basis state) |
| QAOA solver (ideal Aer) | Implemented, tested, runs in about 1 s for 3 robots |
| QAOA solver (FakeKingston noise model) | Implemented, tested (slow test), about 100–300 s per 3-robot solve |
| Non-blocking QAOA backend for ROS | Implemented, tested |
| Metrics (approximation ratio, P(optimal), gain) | Implemented, tested |
| Bloch sphere and dashboard plots | Implemented, output checked by eye |
| IBM Quantum backend (`ibm_runtime.py`) | Run on `ibm_fez`: a 3-robot smoke test, and 120 jobs on 21–22 Dec 2026 (see `results/hardware_2122dec/`) |
| ROS 2 node (`node.py`) | Built and run under ROS 2 Lyrical on WSL2 Ubuntu 26.04. Not verified under ROS 2 Jazzy. The bridge check (`examples/ros_bridge_check.py`) has committed simulated and local runs (`results/ros_bridge_check`, `results/ros_bridge_anneal_fallback`); the IBM hardware bridge run is kept on the author's machine and not committed |

Development used Python 3.13 and Qiskit 2.6.3, Aer 0.18.4, qiskit-ibm-runtime 0.53.0. ROS 2 Jazzy targets Python 3.12, so check the install on a Jazzy machine.

Test count: 91 fast tests, plus one slow noisy-simulator test (`pytest -m slow`).

## Documentation

- `CONTRIBUTING.md`: setup, tests, pull requests.
- `docs/writing_a_backend.md`: how to add a cloud quantum backend.
- `CHANGELOG.md`: what has changed and what is verified.

## How a quantum plan is produced

Each control cycle the planner runs the classical fallback. A quantum job is submitted only when the gate allows it. The quantum plan is applied only if it is valid, arrives before its deadline, and beats the fallback's cost.

```mermaid
flowchart LR
    REQ["Waypoint request<br/>cost matrix: robots x waypoints"] --> GATE{"Gate (gate.py)<br/>L/T above 0.15?"}
    GATE -->|"no: block"| FB
    GATE -->|"yes: quantum allowed"| PLAN["AsyncPlanner (planner.py)"]
    PLAN --> FB["Classical fallback<br/>every tick (greedy by default)"]
    PLAN --> QB["Quantum backend (backends/)"]

    subgraph QPATH ["Quantum path: one job"]
        direction TB
        QUBO["QUBO (qubo.py)<br/>cost + one-hot penalties<br/>n*n binary variables"] --> ISING["Ising cost operator<br/>to_ising"]
        ISING --> CIRC["Parameterised circuit<br/>QAOA: cost layer + mixer, p layers<br/>one qubit per (robot, waypoint)"]
        CIRC --> MEAS["Measure every qubit<br/>shots per job"]
        MEAS --> DEC["Decode each bitstring<br/>keep only one-per-row, one-per-column"]
    end

    QB --> QUBO
    QB -. "device choice" .-> DEV["Aer simulator (local)<br/>IBM ibm_fez (hardware)<br/>D-Wave sampler (dimod)"]
    DEC --> CHECK{"Valid, before deadline,<br/>cheaper than fallback?"}
    FB --> CHECK
    CHECK -->|"yes"| APPLY["Apply quantum plan"]
    CHECK -->|"no"| KEEP["Keep fallback plan"]
    APPLY --> LOG["Log: results/planner_log.json"]
    KEEP --> LOG
```

The qubit register is `n*n` qubits for `n` robots and `n` waypoints. Qubit `r*n + w` is `1` when robot `r` takes waypoint `w`. The cost operator comes from the QUBO. QAOA alternates the cost layer and the mixer, and the optimiser tunes their angles to lower the expected cost. Decoded bitstrings that break the one-per-row or one-per-column rule are dropped, which is why the `valid` fraction matters.

## Layout

```
quantum_ros/
  gate.py                 decision rule: blocking, async with lookahead, or skip
  problem.py              waypoint assignment: instance, greedy fallback, exact optimum
  qubo.py                 QUBO encoding, Ising cost operator, decoding
  solvers/                solver registry: classical (hungarian, two_opt, anneal), QUBO (sb, gas), QAOA variants
  qaoa.py                 QAOA solver, ideal or FakeKingston-noisy, optional warm start
  planner.py              AsyncPlanner: fallback every tick, quantum plan when it arrives in time
  metrics.py              approximation ratio, P(optimal), gain over greedy
  viz.py                  Bloch spheres and benchmark dashboards (matplotlib, headless)
  benchmark.py            CSV log of planner decisions
  backends/
    base.py               QuantumBackend interface
    simulator.py          random-sampling stand-in (no QAOA)
    qaoa_backend.py       QAOA on Aer, synchronous (for scripts)
    threaded.py           QAOA on a worker thread, non-blocking (for ROS)
    ibm_runtime.py        IBM Quantum job mode (run on ibm_fez)
    dwave.py              D-Wave backend via dimod (local neal sampler by default)
  node.py                 ROS 2 wrapper (run on ROS 2 Lyrical; bridge results committed)
tests/                    pytest suite
examples/
  run_simulation.py       planner runs with the random backend, writes CSV
  run_qaoa_benchmark.py   greedy vs QAOA on random instances, writes CSV, dashboard, Bloch spheres
results/                  benchmark outputs (not committed)
```

## Run the tests

```
python3 -m pytest -q -m "not slow"     # fast suite
python3 -m pytest -q -m slow           # noisy FakeKingston run
```

## Run the benchmarks

```
python3 examples/run_qaoa_benchmark.py --episodes 6 --size 3 --out results
python3 examples/run_qaoa_benchmark.py --episodes 4 --size 3 --noisy --maxiter 30 --out results/noisy
```

The noisy run is slow: about 100–300 s per episode on this machine.

## What the benchmarks show so far

These are preliminary, from very small samples, and should not be read as a result.

- **Ideal QAOA, p = 1, 3 robots (6 episodes):** the planner applied the QAOA plan in 1 episode. In that episode the approximation ratio rose from 0.66 to 0.77. Greedy was already optimal or close in the other 5.
- **Noisy QAOA, FakeKingston, p = 1, 3 robots (4 episodes):** applied in 1 episode, where the ratio rose from 0.99 to 1.00.
- **Main bottleneck is feasibility, not noise.** Only 0–6% of QAOA samples decode to a valid one-hot assignment at p = 1. Most samples break a row or column constraint. The penalty encoding is the likely cause, which fits the paper's remark that qubit budgets force decomposition.

### Penalty and depth sweep (ideal Aer, 20 instances, 3 robots)

`examples/sweep_penalty.py`, penalty = multiplier × (cost spread + 1).

| depth | penalty × | valid samples | plan applied | mean ratio |
|---|---|---|---|---|
| 1 | 0.5 | 3.9% | 20% | 0.942 |
| 1 | 1.0 | 2.4% | 35% | 0.973 |
| 1 | 2.0 | 4.0% | 30% | 0.963 |
| 1 | 4.0 | 3.6% | 25% | 0.929 |
| 2 | 0.5 | 2.0% | 45% | 0.992 |
| 2 | 1.0 | 5.0% | 20% | 0.936 |
| 2 | 2.0 | 2.9% | 35% | 0.955 |
| 2 | 4.0 | 4.8% | 30% | 0.970 |

- Greedy alone averages a ratio of 0.898 on these instances and is optimal in 11 of 20.
- Penalty weight does not fix feasibility. The valid fraction stays between 2% and 5% at every setting, so the penalty is not the main cause.
- Depth 2 helps the ratio slightly (best: 0.992 at penalty × 0.5), but the valid fraction does not improve.
- In 9 of 80 runs, no sample was valid at all. In those runs the planner falls back to greedy, which is the safe behaviour.

### Feasibility-preserving QAOA (XY mixer), 30 instances, 3 robots

`quantum_ros/qaoa_xy.py` keeps each robot's row one-hot with XY mixers on each row, and keeps the column constraint as a penalty. `examples/benchmark_xy.py` runs paired comparisons against greedy.

| method | mean ratio | diff vs greedy (95% CI) | Wilcoxon p | plan applied | optimal | valid samples |
|---|---|---|---|---|---|---|
| greedy | 0.920 | — | — | — | 60% (18/30) | — |
| standard QAOA, p = 1 | 0.965 | +0.044 [+0.014, +0.081] | 0.012 | 27% | 73% | 3.3% |
| XY QAOA, p = 1 | 0.9995 | +0.079 [+0.037, +0.126] | 0.002 | 40% | 97% | 37.8% |
| XY QAOA, p = 2 | 0.9995 | +0.079 [+0.037, +0.126] | 0.002 | 40% | 97% | 41.6% |

- The row constraint holds exactly. The row-feasible probability is 1.0 for random angles at p = 1 and p = 2, and the initial state is feasible.
- Valid samples rise from about 3% to about 38–42%. This answers the bottleneck from the sweep: the fix is the mixer, not the penalty weight.
- Caveats: "optimal" counts the best of 256 shots, chosen with a classical cost check, as the paper does. The p = 1 and p = 2 rows match closely, so depth is not yet showing a benefit here. The sample is three robots only.

### Four robots, 30 instances (16 qubits)

| method | mean ratio | diff vs greedy (95% CI) | Wilcoxon p | plan applied | optimal | valid samples |
|---|---|---|---|---|---|---|
| greedy | 0.854 | — | — | — | 20% (6/30) | — |
| standard QAOA, p = 1 | 0.860 | +0.006 [+0.000, +0.014] | 0.18 | 7% | 23% | 0.3% |
| XY QAOA, p = 1 | 0.942 | +0.088 [+0.049, +0.129] | 0.0003 | 57% | 60% | 13.3% |
| XY QAOA, p = 2 | 0.954 | +0.099 [+0.065, +0.136] | 0.0001 | 70% | 53% | 14.8% |

- With the XY mixer, the gain over greedy is significant at both depths. Standard QAOA gives essentially no gain.
- Valid samples fall to about 13–15% at four robots, from 38–42% at three. Feasibility gets harder with size, so the column constraint is the next limit.
- Depth 2 helps more at four robots (+0.099 against +0.088 at depth 1), though the "optimal" column is lower for p = 2 than for p = 1 and needs a closer look.

Next experiments that would make these numbers meaningful: the four-robot result, the paper's ideal-versus-noisy comparison across sizes 3 to 6, and a mixer that also keeps columns feasible.

## Decision rule (from the paper, Section 5.15)

- L / T at most 0.15: blocking is allowed.
- Otherwise: asynchronous, with lookahead depth D = ceil(L / T).
- Serial queue with L >= T: skip the quantum call.
- With no latency measurements yet: asynchronous only, never blocking.

Here L is the round-trip latency of the QPU service and T is the duration of one batch of robot motion.

## Notes on the IBM backend

- Open Plan gives 10 minutes of QPU time per rolling 28-day window. The backend tracks usage against a budget you set.
- Job mode only. Sessions are not available on Open Plan.
- Angles are optimised on the noise-calibrated simulator first (paper's "train ideal, execute noisy"), then the job runs on the device once. `precompute()` is slow, so call it offline.

## Permutation-subspace QAOA (row and column feasible)

`quantum_ros/qaoa_perm.py` keeps the state on the n! valid assignments. The mixer swaps the waypoints of two robots, which maps valid assignments to valid ones, so both constraints hold exactly. This is a classical simulation of the valid subspace, not a gate-level circuit.

Benchmark: 30 instances per size, same seed and generator as the XY benchmark. Controls: `random_best` is the best of 256 uniformly random permutations, with no quantum part. `p_opt` is the exact single-shot probability of an optimal permutation.

| robots | greedy | random_best | perm p=1 | perm p=2 | perm p=3 | p_opt uniform | p_opt perm p=1 / p=2 / p=3 |
|---|---|---|---|---|---|---|---|
| 3 | 0.920 | 1.000 | 1.000 | 1.000 | 1.000 | 0.167 | 0.408 / 0.530 / 0.581 |
| 4 | 0.854 | 1.000 | 1.000 | 1.000 | 1.000 | 0.042 | 0.114 / 0.123 / 0.119 |
| 5 | 0.861 | 1.000 | 0.988 | 0.997 | 0.995 | 0.008 | 0.021 / 0.019 / 0.023 |
| 6 | 0.859 | 0.966 | 0.966 | 0.959 | 0.962 | 0.001 | 0.006 / 0.002 / 0.003 |

Reading the table:
- Best-of-256 saturates at n=3 and n=4 even for uniform random sampling. Those sizes don't test the method.
- The single-shot probability of the optimum is 2 to 4 times the uniform value at n=5 and n=6 at depth 1. Depth 2 and 3 do not raise it further.
- At n=6, no quantum variant beats the random control on the ratio (0.957 to 0.966 against 0.966). Greedy is also close.
- Conclusion for now: the feasibility-preserving mixer does concentrate probability on good plans, but that has not yet translated into a better final plan than sampling. The earlier XY-mixer tables were not run against this random control, so their "optimal" rates should be read with the same caution.

## Single-shot check for the XY mixer (correction to the XY tables)

The XY tables above report "optimal" as the best of 256 shots. At n=3 and n=4, uniform random sampling already reaches the optimum that often, so those rates say little about the mixer. `examples/xy_popt.py` measures the exact single-shot probability of an optimal assignment instead.

Three robots, 30 instances, same instances as the XY benchmark:

| method | single-shot p_opt | ratio to uniform | paired test vs uniform | valid mass |
|---|---|---|---|---|
| uniform random (1/6 for a unique optimum) | 0.167 | 1.00 | — | 1.00 |
| XY QAOA p=1 | 0.075 | 0.45 | p = 1e-5 | 0.37 |
| XY QAOA p=2 | 0.089 | 0.53 | p = 3e-3 | 0.41 |

At n=3 the XY mixer puts less probability on the optimum than uniform sampling does, because most of its mass falls on assignments that break the column constraint. The permutation mixer at the same size gives 0.41 to 0.58 (about 2.5 to 3.5 times uniform). A rerun on a different machine gave slightly different n=3 values (p=1 0.080, p=2 0.078 at 0.48 and 0.47 times uniform); the conclusion is the same. The earlier run is not kept.

Four robots, 30 instances (uniform 1/24 for a unique optimum, mean 0.042):

| method | single-shot p_opt | ratio to uniform | paired test vs uniform | valid mass |
|---|---|---|---|---|
| XY QAOA p=1 | 0.011 | 0.26 | p = 4e-6 | 0.14 |
| XY QAOA p=2 | 0.009 | 0.21 | p = 4e-6 | 0.14 |

At four robots the XY mixer is even further below uniform. The permutation mixer gives 0.11 to 0.12 (about 2.7 times uniform) at the same size.

## Tests and timing without hardware

- `tests/test_ibm_backend.py` runs the IBM backend's submit and poll path on a 20-qubit fake device with an ideal Aer sampler. It uses no token and no QPU, so it checks the code path, not hardware behaviour.
- `examples/tick_timing.py` measures the planner's own CPU time per control cycle: at most about 0.3 ms at the 99th percentile for 3 to 8 robots, against a 50 ms budget at 20 Hz. This excludes ROS executor overhead, which is not measured here.

## Permutation QAOA against the random control (pre-specified test)

`examples/perm_vs_random.py`. Rule fixed in advance: a method "beats random" only if the 95% bootstrap CI of the mean paired difference in approximation ratio lies entirely above 0. 100 fresh instances per run, 256 shots, 60 optimiser steps.

| robots | seed | perm p=1 | perm p=2 | perm p=3 |
|---|---|---|---|---|
| 5 | 2026 | −0.009 [−0.017, −0.001], loses | −0.004 [−0.012, +0.003], no difference | −0.006 [−0.015, +0.001], no difference |
| 6 | 2026 | +0.010 [−0.004, +0.025], no difference | +0.007 [−0.007, +0.021], no difference | +0.020 [+0.007, +0.033], beats |
| 6 | 7 (replication) | +0.019 [+0.004, +0.034], beats | +0.015 [+0.002, +0.028], beats | +0.022 [+0.009, +0.036], beats |

Reading the table:
- At n=5 the mixer is no better than random sampling, and depth 1 is slightly worse.
- At n=6 the gain is small (about 0.01 to 0.02 in approximation ratio) and depends on the seed. Depth 3 passed on both seeds. Depths 1 and 2 passed only on the replication.
- Three depths were tested, so single depth results need correction for multiple comparisons. This is a small effect at one size, not a demonstrated advantage. A confirmation at n=7 (5,040 permutations) with fresh seeds is the next test.

### Confirmation at 7 robots (depth 3 only, fixed in advance)

`examples/perm_vs_random.py --size 7 --instances 100 --seed 2026 --depths 3` (5,040 permutations, 256 shots, 60 optimiser steps). Depth 3 was the one primary test, chosen because it was the depth that passed at n=6 on both seeds.

| method | mean ratio | diff vs random | 95% CI | Wilcoxon p | verdict |
|---|---|---|---|---|---|
| random best-of-256 | 0.883 | — | — | — | — |
| greedy | 0.823 | −0.060 | [−0.075, −0.046] | 5e-11 | loses |
| perm p=3 | 0.897 | +0.014 | [+0.002, +0.027] | 0.049 | beats |

The n=7 result is just above the decision threshold. Across the depth 3 runs, the gain over random is +0.020 (n=6, seed 2026), +0.022 (n=6, seed 7) and +0.014 (n=7). At n=5 depth 3 showed no difference. This is a consistent small effect at 6 and 7 robots, not a large one. Its size on hardware is untested.

## First run on IBM hardware (smoke test)

`examples/ibm_smoke.py`, device `ibm_fez`, 3 robots, 512 shots, fixed angles (0.4, 0.3), no optimisation.
- Valid assignments: 23 of 512 shots (4.5%). Every returned plan was a valid assignment.
- Best measured plan (0, 1, 2) has cost 5.5, which is the optimum for that instance.
- QPU time used: 3.0 s of the 10-minute Open Plan budget.

This confirms the cloud path works end to end. It is not a performance result. The fixed angles were not trained, and the valid fraction is far below the simulated 37% with optimised angles, so noise and the untrained angles both matter. The next run should use angles trained on the noisy simulator.
