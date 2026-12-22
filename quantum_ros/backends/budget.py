"""Persistent QPU budget for the IBM Open Plan (10 minutes per rolling 28 days).

Each submitted job reserves an estimate before it runs, so jobs still in flight count against
the budget. When a job finishes, its reservation is replaced by the measured usage. Reservations
and settled charges are written to a JSON file, so a restarted node cannot reset the count.
A reservation whose job never settles stays counted until it is settled (for example, by
reconciling it against IBM on the next start).
"""

import json
import os
import time
from typing import Dict, List, Optional

WINDOW_S = 28 * 24 * 3600.0
DEFAULT_LEDGER = os.path.join(os.path.expanduser("~"), ".quantum_ros", "ibm_budget.json")


class BudgetExhausted(RuntimeError):
    """Raised when a submission would exceed the rolling QPU budget."""


import threading


def _locked(method):
    import functools

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class BudgetLedger:
    _lock = threading.RLock()  # shared: submit thread and control loop both write

    def __init__(self, path: str = DEFAULT_LEDGER, budget_s: float = 600.0, clock=time.time):
        self.path = path
        self.budget_s = budget_s
        self._clock = clock
        self._charges: List[List[float]] = []  # [timestamp, seconds] of settled jobs
        self._pending: Dict[str, list] = {}  # job_id -> [timestamp, reserved seconds, ibm_job_id|None]
        self._load()

    # ---- persistence -------------------------------------------------------------------
    @_locked
    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path) as f:
            data = json.load(f)
        self._charges = [list(c) for c in data.get("charges", [])]
        self._pending = {k: list(v) + [None] * (3 - len(v)) for k, v in data.get("pending", {}).items()}

    @_locked
    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"charges": self._charges, "pending": self._pending}, f, indent=2)
        os.replace(tmp, self.path)  # atomic on the same filesystem

    # ---- accounting --------------------------------------------------------------------
    @_locked
    def _prune(self) -> None:
        cutoff = self._clock() - WINDOW_S
        self._charges = [c for c in self._charges if c[0] >= cutoff]

    @_locked
    def used_s(self) -> float:
        self._prune()
        return sum(c[1] for c in self._charges) + sum(p[1] for p in self._pending.values())

    @_locked
    def remaining_s(self) -> float:
        return self.budget_s - self.used_s()

    @_locked
    def reserve(self, job_id: str, estimate_s: float) -> None:
        if self.remaining_s() < estimate_s:
            raise BudgetExhausted(
                f"QPU budget too low for another job: {self.remaining_s():.1f}s left, "
                f"job estimate {estimate_s:.1f}s"
            )
        self._pending[job_id] = [self._clock(), float(estimate_s), None]
        self._save()

    @_locked
    def attach_ibm_id(self, job_id: str, ibm_job_id: str) -> None:
        """Record IBM's own job ID, so a later start can ask IBM what the job used."""
        if job_id in self._pending:
            self._pending[job_id][2] = ibm_job_id
            self._save()

    @_locked
    def settle(self, job_id: str, actual_s: Optional[float]) -> None:
        """Replace a reservation with the measured usage. None keeps the reserved estimate."""
        entry = self._pending.pop(job_id, None)
        if entry is None:
            return
        seconds = entry[1] if actual_s is None else float(actual_s)
        self._charges.append([entry[0], seconds])
        self._save()

    @_locked
    def pending_jobs(self) -> List[str]:
        return list(self._pending)

    @_locked
    def pending_ibm_ids(self) -> Dict[str, Optional[str]]:
        return {job_id: entry[2] for job_id, entry in self._pending.items()}
