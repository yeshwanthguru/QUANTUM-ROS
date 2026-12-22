"""Decode the top bitstrings of the five 1024-shot IBM jobs (21 Dec, 17:56-18:00 UTC).

Scenario index is the position in make_scenario(2, 5). The mapping is an
assumption: the job labels say requests 0-4, not which instance they solved.
"""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "examples")
from qiskit_ibm_runtime import QiskitRuntimeService
from quantum_ros.qubo import decode, bits_from_bitstring
from quantum_ros.problem import total_cost, is_valid, greedy, optimum
from robot_demo import make_scenario

BRIDGE_JOBS = {
    0: "dckmgh1kg2os73emjr90",
    1: "dckmgvss3rfc73bch9p0",
    2: "dckmhepkg2os73emjsa0",
    3: "dckmhtss3rfc73bchaog",
    4: "dckmicss3rfc73bchb6g",
}
TOP_K = 5


def main():
    scen = make_scenario(2, 5)
    svc = QiskitRuntimeService()
    for idx, jid in BRIDGE_JOBS.items():
        inst = scen[idx][2]
        n_tasks = len(inst.costs[0])
        n_bits = len(inst.costs) * n_tasks
        counts = svc.job(jid).result()[0].data.meas.get_counts()
        total = sum(counts.values())
        g = total_cost(inst, greedy(inst))
        o = optimum(inst)
        o_cost = total_cost(inst, o) if o is not None else None
        print(f"\nscenario {idx}  job {jid}  shots {total}")
        print(f"  greedy {g:.4f}  optimum {o_cost}")
        top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:TOP_K]
        for bits, n in top:
            a = decode(bits_from_bitstring(bits, n_bits), n_tasks)
            if a is None or not is_valid(inst, a):
                print(f"  {bits}  count={n}  infeasible")
            else:
                print(f"  {bits}  count={n}  cost={total_cost(inst, a):.6f}")


if __name__ == "__main__":
    main()
