"""IBM Quantum backend using qiskit-ibm-runtime job mode.

NOT TESTED: this needs an IBM Quantum account and a token, which the development
environment does not have. The code follows the documented runtime API for job mode
(SamplerV2 via a Batch-free `run`, then `job.result()`). Run it once with a real token
on a small instance before trusting it.

Open Plan allows job or batch mode only, not sessions. The default poll interval is
0.5 s. Budget: Open Plan gives 10 minutes of QPU time per rolling 28-day window, so
this backend refuses submissions once the caller's budget is spent.
"""

from typing import Dict, List

from quantum_ros.backends.base import Result
import time
import json
import os
import uuid

from quantum_ros.backends.budget import DEFAULT_LEDGER, BudgetLedger
from quantum_ros.problem import Instance, total_cost
from quantum_ros.qaoa import solve_qaoa
from quantum_ros.qubo import bits_from_bitstring, build_qubo, decode, to_ising

# One 512-shot job on ibm_fez took 3.0 s of QPU time in the first hardware run. Reserve more
# than that per job, so a job still in flight is not under-counted against the budget.
DEFAULT_JOB_ESTIMATE_S = 10.0
STATUS_CHECK_S = 1.0
DEFAULT_ANGLE_CACHE = os.path.join(os.path.dirname(DEFAULT_LEDGER), "angle_cache.json")


def _ibm_timestamps(job):
    """IBM's own job timestamps (created, running, finished) as strings, or {} if not reported."""
    try:
        stamps = ((job.metrics() or {}).get("timestamps") or {})
        return {k: str(v) for k, v in stamps.items()}
    except Exception:
        return {}


def _actual_usage_s(job):
    """QPU seconds a finished job used, or None if IBM does not report it.

    IBM reports usage in the job's metrics (`usage.qpu_charge_time_seconds`), which is what the
    first hardware run returned. Falls back to a `usage()` method if a version provides one."""
    try:
        metrics = job.metrics()
        seconds = (metrics or {}).get("usage", {}).get("qpu_charge_time_seconds")
        if seconds is not None:
            return float(seconds)
    except Exception:
        pass
    usage = getattr(job, "usage", None)
    if callable(usage):
        try:
            value = usage()
            if value:
                return float(value)
        except Exception:
            pass
    return None


class IBMRuntimeBackend:
    """Submit QAOA sampling jobs to an IBM device, and poll them without blocking."""

    def __init__(self, backend_name: str = "", service=None, budget_s: float = 600.0, shots: int = 1024,
                 reps: int = 1, device=None, sampler=None, ledger_path: str = DEFAULT_LEDGER,
                 job_estimate_s: float = DEFAULT_JOB_ESTIMATE_S, angle_cache_path: str = DEFAULT_ANGLE_CACHE):
        """`device` and `sampler` are injected in tests, where no account or QPU is available.
        Without them, the device comes from QiskitRuntimeService and jobs use SamplerV2 in job mode.
        The budget is kept in `ledger_path`, so it survives restarts."""
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

        self.service = service
        if device is None:
            self.service = service or QiskitRuntimeService()
            device = self.service.backend(backend_name)
        self.device = device
        self._sampler = sampler
        self.sampler_cls = SamplerV2
        self.budget_s = budget_s
        self.ledger = BudgetLedger(ledger_path, budget_s=budget_s)
        self.job_estimate_s = job_estimate_s
        self.shots = shots
        self.reps = reps
        self._jobs: Dict[str, dict] = {}
        self._param_cache: Dict[tuple, tuple] = {}
        self.angle_cache_path = angle_cache_path
        self._load_angle_cache()
        # Settle reservations left by earlier runs, using the usage IBM reports for them.
        self.job_timings: List[dict] = []  # one per finished job: IBM's and our own clocks
        self.reconciled = self.reconcile() if self.service is not None else []

    def reconcile(self) -> List[str]:
        """Settle reservations whose IBM job has finished. Jobs still running stay reserved."""
        settled = []
        for job_id, ibm_job_id in self.ledger.pending_ibm_ids().items():
            if not ibm_job_id or job_id in {e["ledger_key"] for e in self._jobs.values()}:
                continue
            try:
                job = self.service.job(ibm_job_id)
                status = job.status()
            except Exception:
                continue  # unknown job or IBM unreachable: keep the reservation
            if status not in ("DONE", "ERROR", "CANCELLED"):
                continue
            self.ledger.settle(job_id, _actual_usage_s(job))
            settled.append(job_id)
        return settled

    def remaining_budget_s(self) -> float:
        return self.ledger.remaining_s()

    @staticmethod
    def _angle_key(instance: Instance, reps: int) -> str:
        return json.dumps({"costs": instance.costs, "reps": reps})

    def _load_angle_cache(self) -> None:
        if not os.path.exists(self.angle_cache_path):
            return
        with open(self.angle_cache_path) as f:
            for key, params in json.load(f).items():
                self._param_cache[key] = tuple(params)

    def _save_angle_cache(self) -> None:
        os.makedirs(os.path.dirname(self.angle_cache_path) or ".", exist_ok=True)
        tmp = self.angle_cache_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({k: list(v) for k, v in self._param_cache.items() if isinstance(k, str)}, f, indent=2)
        os.replace(tmp, self.angle_cache_path)

    def precompute(self, instance: Instance) -> tuple:
        """Optimise QAOA angles on the noisy simulator, once per instance. Cached on disk, so a
        restarted node reuses earlier angles instead of retraining them (minutes per instance)."""
        key = self._angle_key(instance, self.reps)
        if key not in self._param_cache:
            self._param_cache[key] = tuple(solve_qaoa(instance, reps=self.reps, noisy=True, maxiter=40).params)
            self._save_angle_cache()
        return self._param_cache[key]

    def submit(self, job_id: str, instance: Instance, now: float, warm_start=None) -> None:
        """With async_submit set, queue the submission on a worker thread, so the control loop never waits for
        transpile or precompute. A failure is re-raised by the next poll()."""
        if warm_start is not None:
            raise NotImplementedError("warm-started submission is not wired for the IBM backend")
        if not getattr(self, "async_submit", False):
            return self._submit_blocking(job_id, instance, now)
        if not hasattr(self, "_submit_pool"):
            from concurrent.futures import ThreadPoolExecutor

            self._submit_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ibm-submit")
            self._submitting = {}
        self._submitting[job_id] = self._submit_pool.submit(self._submit_blocking, job_id, instance, now)

    def _reap_submissions(self) -> None:
        for jid in list(getattr(self, "_submitting", {})):
            fut = self._submitting[jid]
            if fut.done():
                del self._submitting[jid]
                fut.result()  # re-raises BudgetExhausted or IBM errors in the caller

    def _submit_blocking(self, job_id: str, instance: Instance, now: float) -> None:
        from qiskit import transpile
        from qiskit.circuit.library import QAOAAnsatz
        from qiskit.transpiler import generate_preset_pass_manager

        qubo = build_qubo(instance)
        ansatz = QAOAAnsatz(cost_operator=to_ising(qubo), reps=self.reps).decompose(reps=3)
        # Parameters are fixed to a neutral start here; a full loop would optimise them with
        # classical feedback, which needs one job per optimiser step and is outside Open Plan budget.
        # Train-ideal-execute-noisy: angles are optimised on the noise-calibrated simulator
        # (FakeKingston, offline, no QPU time), then executed once on the device.
        trained_params = self.precompute(instance)
        measured = ansatz.measure_all(inplace=False)
        pm = generate_preset_pass_manager(backend=self.device, optimization_level=1)
        isa = pm.run(measured)
        bound = isa.assign_parameters(dict(zip(ansatz.parameters, trained_params)))
        sampler = self._sampler if self._sampler is not None else self.sampler_cls(mode=self.device)
        # Reserve before the job leaves this process. BudgetExhausted stops the submission here.
        # The ledger key is unique across runs: planner job IDs restart at job-1 on every start.
        ledger_key = uuid.uuid4().hex
        self.ledger.reserve(ledger_key, self.job_estimate_s)
        try:
            job = sampler.run([bound], shots=self.shots)
        except Exception:
            self.ledger.settle(ledger_key, 0.0)  # nothing ran, so nothing is charged
            raise
        ibm_job_id = job.job_id() if hasattr(job, "job_id") else None
        if ibm_job_id:
            self.ledger.attach_ibm_id(ledger_key, str(ibm_job_id))
        self._jobs[job_id] = {"job": job, "instance": instance, "qubo": qubo, "submitted_at": now,
                              "ledger_key": ledger_key, "ibm_job_id": str(ibm_job_id) if ibm_job_id else None,
                              "submitted_wall": time.time()}

    def poll(self, now: float) -> List[Result]:
        self._reap_submissions()
        out = []
        for job_id in list(self._jobs):
            entry = self._jobs[job_id]
            # Waiting for IBM and fetching counts run on a watcher thread, so this
            # control-loop call only reads finished futures and settles the ledger.
            if "watch" not in entry:
                entry["watch"] = self._start_watch(entry["job"], entry["instance"], entry["qubo"])
            if getattr(self, "async_submit", False):
                if not entry["watch"].done():
                    continue
            else:
                try:
                    entry["watch"].result(timeout=5.0)  # blocking mode: wait briefly, then skip
                except TimeoutError:
                    continue
            del self._jobs[job_id]
            status, samples, usage_s, timings = entry["watch"].result()
            self.ledger.settle(entry["ledger_key"], usage_s)
            if status != "DONE":
                continue
            self.job_timings.append({
                "job_id": job_id, "ibm_job_id": entry.get("ibm_job_id"),
                "submitted_wall": entry.get("submitted_wall"), "seen_wall": time.time(),
                "ibm": timings,
            })
            out.append(Result(job_id=job_id, samples=tuple(samples), finished_at=now))
        return out

    def shutdown(self, wait_s: float = 30.0) -> List[dict]:
        """Drain submissions, wait up to wait_s for running jobs, cancel the rest,
        and settle the ledger with the usage each job consumed. Jobs that never
        report back keep their reservation, which reconcile() handles on restart."""
        pool = getattr(self, "_submit_pool", None)
        if pool is not None:
            pool.shutdown(wait=True)
            self._reap_submissions()
        records = []
        deadline = time.monotonic() + wait_s
        for job_id in list(self._jobs):
            entry = self._jobs[job_id]
            base = {"job_id": job_id, "submitted_at": entry.get("submitted_at"),
                    "ibm_job_id": entry.get("ibm_job_id")}
            try:
                if "watch" not in entry:
                    entry["watch"] = self._start_watch(entry["job"], entry["instance"], entry["qubo"])
                try:
                    status, _s, usage_s, _t = entry["watch"].result(
                        timeout=max(0.0, deadline - time.monotonic()))
                except TimeoutError:
                    try:
                        entry["job"].cancel()
                    except Exception as exc:
                        print(f"cancel failed for {job_id}: {exc}", flush=True)
                    try:
                        status, _s, usage_s, _t = entry["watch"].result(timeout=60.0)
                    except TimeoutError:
                        records.append({**base, "outcome": "unresolved at shutdown"})
                        continue
                self.ledger.settle(entry["ledger_key"], usage_s)
                del self._jobs[job_id]
                records.append({**base, "outcome": f"ended at shutdown: {status}", "usage_s": usage_s})
            except Exception as exc:
                records.append({**base, "outcome": f"error at shutdown: {exc}"})
        return records

    def _start_watch(self, job, instance, qubo):
        """Watch one job on a daemon thread, so an unfinished job never blocks interpreter exit."""
        import threading
        from concurrent.futures import Future

        fut = Future()

        def run():
            try:
                fut.set_result(self._fetch_outcome(job, instance, qubo))
            except BaseException as exc:
                fut.set_exception(exc)

        threading.Thread(target=run, daemon=True, name="ibm-watch").start()
        return fut

    def _fetch_outcome(self, job, instance, qubo):
        """Runs on a watcher thread: waits for IBM, then decodes counts and reads usage."""
        while job.status() not in ("DONE", "ERROR", "CANCELLED"):
            time.sleep(STATUS_CHECK_S)
        status = job.status()
        usage_s = _actual_usage_s(job)
        timings = _ibm_timestamps(job)
        if status != "DONE":
            return status, [], usage_s, timings
        pub = job.result()[0]
        counts = pub.data.meas.get_counts()
        n = instance.size
        samples = []
        for bitstring, c in sorted(counts.items(), key=lambda kv: -kv[1]):
            bits = bits_from_bitstring(bitstring, qubo.num_qubits)
            a = decode(bits, n)
            if a is not None:
                samples.extend([a] * c)
        samples.sort(key=lambda a: total_cost(instance, a))
        return status, samples, usage_s, timings
