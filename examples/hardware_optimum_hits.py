from qiskit_ibm_runtime import QiskitRuntimeService
from robot_demo import make_scenario
from quantum_ros.problem import optimum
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
    opt = tuple(optimum(inst))
    counts = service.job(jid).result()[0].data.meas.get_counts()
    total = sum(counts.values())
    for name, order in ORDERS.items():
        hits = 0
        for bits, n in counts.items():
            a = decode([int(c) for c in order(bits)], N)
            if a is not None and tuple(a) == opt:
                hits += n
        print(f"request {i} {name:8s} optimum shots {hits}/{total}  optimum={opt}")
