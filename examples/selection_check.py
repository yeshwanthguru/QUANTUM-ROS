from qiskit_ibm_runtime import QiskitRuntimeService
from robot_demo import make_scenario
from quantum_ros.problem import greedy, total_cost
from quantum_ros.qubo import decode

JOBS = [
    "dckmgh1kg2os73emjr90",
    "dckmgvss3rfc73bch9p0",
    "dckmhepkg2os73emjsa0",
    "dckmhtss3rfc73bchaog",
    "dckmicss3rfc73bchb6g",
]
N = 3
ORDERS = {"printed": lambda s: s, "reversed": lambda s: s[::-1]}

service = QiskitRuntimeService()
scenario = make_scenario(2, 5)

for i, (jid, (_, _, inst)) in enumerate(zip(JOBS, scenario)):
    g = total_cost(inst, greedy(inst))
    counts = service.job(jid).result()[0].data.meas.get_counts()
    for name, order in ORDERS.items():
        valid = []
        for bits, n in counts.items():
            a = decode([int(c) for c in order(bits)], N)
            if a is not None:
                valid.append((n, tuple(a)))
        if not valid:
            print(f"request {i} {name:8s} no valid samples")
            continue
        valid.sort(key=lambda t: -t[0])  # most frequent first
        top_n, top_a = valid[0]
        top_cost = total_cost(inst, top_a)
        best_cost = min(total_cost(inst, a) for _, a in valid)
        print(
            f"request {i} {name:8s} greedy {g:.4f} | "
            f"most-frequent valid: cost {top_cost:.4f} (count {top_n}) | "
            f"best valid cost {best_cost:.4f} | "
            f"beats_greedy_by_frequency={top_cost < g - 1e-9}"
        )
