"""Benchmark of the new solvers on seeded instances, against the brute-force optimum.

Classical and QUBO solvers: 4 robots, 20 instances.
QAOA cold vs warm-started (greedy plan as the warm start): 3 robots, 20 instances (QAOA at 4 robots
takes about 30-50 s per solve, so it is not in this run).
"""
import itertools, json, random, statistics, time
from quantum_ros.problem import Instance, total_cost, is_valid
from quantum_ros.solvers import get_solver
from quantum_ros.qaoa import solve_qaoa
from quantum_ros.backends.dwave import DWaveQUBOBackend

def make(n, seed):
    rng = random.Random(seed)
    return Instance(costs=tuple(tuple(round(rng.uniform(0, 10), 2) for _ in range(n)) for _ in range(n)))

def opt(inst):
    return min(total_cost(inst, p) for p in itertools.permutations(range(inst.size)))

def summarize(rows):
    return {
        "valid": round(sum(r["valid"] for r in rows) / len(rows), 3),
        "optimal": round(sum(r["optimal"] for r in rows) / len(rows), 3),
        "mean_gap": round(statistics.mean(r["gap"] for r in rows), 4),
        "median_s": round(statistics.median(r["time_s"] for r in rows), 4),
    }

out = {"classical_qubo_4robot": {}, "qaoa_3robot": {}}
insts4 = [make(4, s) for s in range(20)]
optima4 = [opt(i) for i in insts4]
for name in ["hungarian", "two_opt", "sb", "gas"]:
    rows = []
    for inst, o in zip(insts4, optima4):
        t = time.perf_counter()
        sol = get_solver(name).solve(inst, seed=1)
        dt = time.perf_counter() - t
        c = total_cost(inst, sol)
        rows.append({"valid": is_valid(inst, sol), "optimal": abs(c - o) < 1e-9, "gap": c - o, "time_s": dt})
    out["classical_qubo_4robot"][name] = summarize(rows)
    print(name, out["classical_qubo_4robot"][name], flush=True)

# D-Wave backend (local neal sampler): best sample of each run.
rows = []
for s, (inst, o) in enumerate(zip(insts4, optima4)):
    b = DWaveQUBOBackend(latency_s=0.0, num_reads=200, seed=s)
    t = time.perf_counter()
    b.submit("j", inst, now=0.0)
    (res,) = b.poll(0.0)
    dt = time.perf_counter() - t
    best = res.samples[0] if res.samples else None
    if best is None:
        rows.append({"valid": False, "optimal": False, "gap": float("nan"), "time_s": dt})
        continue
    c = total_cost(inst, best)
    rows.append({"valid": True, "optimal": abs(c - o) < 1e-9, "gap": c - o, "time_s": dt})
out["classical_qubo_4robot"]["dwave_neal"] = summarize(rows)
print("dwave_neal", out["classical_qubo_4robot"]["dwave_neal"], flush=True)

insts3 = [make(3, s) for s in range(20)]
optima3 = [opt(i) for i in insts3]
for label, warm in [("qaoa_cold", False), ("qaoa_warm_greedy", True)]:
    rows = []
    for s, (inst, o) in enumerate(zip(insts3, optima3)):
        ws = get_solver("greedy").solve(inst) if warm else None
        t = time.perf_counter()
        r = solve_qaoa(inst, reps=1, shots=512, maxiter=60, seed=s, warm_start=ws)
        dt = time.perf_counter() - t
        valid_plans = [a for a in r.samples]
        if not valid_plans:
            rows.append({"valid": False, "optimal": False, "gap": float("nan"), "time_s": dt})
            continue
        best = min(total_cost(inst, a) for a in valid_plans)
        rows.append({"valid": True, "optimal": abs(best - o) < 1e-9, "gap": best - o, "time_s": dt})
    out["qaoa_3robot"][label] = summarize(rows)
    print(label, out["qaoa_3robot"][label], flush=True)

json.dump(out, open("results/solver_bench_new/summary.json", "w"), indent=2)
print("saved")
