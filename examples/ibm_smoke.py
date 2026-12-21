"""One small job on a real IBM device, to check the cloud path end to end.

Run on your own machine. If no account is saved yet, the script asks for your token and CRN in the
terminal (hidden input), then saves the account once.

This script does not take a token and never prints one. It uses fixed QAOA angles, so it skips the
slow noisy training step. It checks that submit, poll and budget accounting work on hardware.
Open Plan allows 10 minutes of QPU time per 28 days, so this job uses a few seconds at most.

Usage: python3 examples/ibm_smoke.py [backend_name]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qiskit_ibm_runtime import QiskitRuntimeService  # noqa: E402

from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend  # noqa: E402
from quantum_ros.problem import Instance, is_valid  # noqa: E402

INSTANCE = Instance(((2.0, 5.0, 7.0), (4.0, 1.0, 6.0), (3.0, 8.0, 2.5)))


def _connect():
    """Use the saved account if there is one; otherwise ask for the token and CRN in this terminal.

    Input is hidden (getpass), and the token is only passed to save_account, never printed or stored
    in the repo. The account is saved under your home folder, as qiskit does for every user.
    """
    try:
        return QiskitRuntimeService()
    except Exception:
        pass
    import getpass

    token = getpass.getpass("IBM API token (input hidden): ").strip()
    crn = input("IBM CRN (paste the full crn:v1:... string, or press Enter if none): ").strip()
    QiskitRuntimeService.save_account(token=token, instance=crn or None,
                                      channel="ibm_quantum_platform", overwrite=True)
    del token
    return QiskitRuntimeService()


def main():
    service = _connect()
    if len(sys.argv) > 1:
        name = sys.argv[1]
    else:
        name = min((b for b in service.backends(operational=True, simulator=False)
                    if b.num_qubits >= 9), key=lambda b: b.status().pending_jobs).name
    print(f"backend: {name}")

    backend = IBMRuntimeBackend(backend_name=name, service=service, shots=512, reps=1)
    backend._param_cache[INSTANCE.costs] = (0.4, 0.3)  # fixed angles: smoke test only
    backend.submit("smoke-1", INSTANCE, now=0.0)

    import time
    results = []
    for _ in range(600):
        results = backend.poll(now=time.time())
        if results:
            break
        time.sleep(2)
    if not results:
        print("no result within 20 minutes; check the job in the IBM dashboard")
        return
    samples = results[0].samples
    valid = [a for a in samples if is_valid(INSTANCE, a)]
    print(f"valid assignments measured: {len(samples)} of 512 shots")
    print(f"all returned plans valid: {all(is_valid(INSTANCE, a) for a in samples)}")
    print(f"QPU time used this session: {backend.used_s:.1f} s")
    print(f"best measured plan: {valid[0] if valid else None}")


if __name__ == "__main__":
    main()
