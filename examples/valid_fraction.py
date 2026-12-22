from qiskit_ibm_runtime import QiskitRuntimeService
from quantum_ros.qubo import decode

JOBS = [
    "dckmgh1kg2os73emjr90",
    "dckmgvss3rfc73bch9p0",
    "dckmhepkg2os73emjsa0",
    "dckmhtss3rfc73bchaog",
    "dckmicss3rfc73bchb6g",
]
N = 3  # robots = tasks

service = QiskitRuntimeService()
ORDERS = {"printed": lambda s: s, "reversed": lambda s: s[::-1]}

for i, jid in enumerate(JOBS):
    counts = service.job(jid).result()[0].data.meas.get_counts()
    total = sum(counts.values())
    for name, order in ORDERS.items():
        valid = sum(
            n for bits, n in counts.items()
            if decode([int(c) for c in order(bits)], N) is not None
        )
        print(f"request {i} {name:8s} valid {valid}/{total} = {valid/total:.3f}")
