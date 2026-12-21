"""Persistent QPU budget ledger: reservations, settlement, restarts and the 28-day window."""

import pytest

from quantum_ros.backends.budget import WINDOW_S, BudgetExhausted, BudgetLedger


class _Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_reserve_then_settle_charges_actual_usage(tmp_path):
    clock = _Clock()
    ledger = BudgetLedger(str(tmp_path / "b.json"), budget_s=600.0, clock=clock)
    ledger.reserve("j1", 10.0)
    assert ledger.remaining_s() == pytest.approx(590.0)
    ledger.settle("j1", 3.0)
    assert ledger.remaining_s() == pytest.approx(597.0)
    assert ledger.pending_jobs() == []


def test_refuses_reservation_beyond_budget(tmp_path):
    ledger = BudgetLedger(str(tmp_path / "b.json"), budget_s=15.0, clock=_Clock())
    ledger.reserve("j1", 10.0)
    with pytest.raises(BudgetExhausted):
        ledger.reserve("j2", 10.0)


def test_state_survives_restart(tmp_path):
    path = str(tmp_path / "b.json")
    clock = _Clock()
    first = BudgetLedger(path, budget_s=600.0, clock=clock)
    first.reserve("j1", 10.0)
    first.settle("j1", 3.0)
    first.reserve("j2", 10.0)  # left in flight, as if the node was killed
    second = BudgetLedger(path, budget_s=600.0, clock=clock)
    assert second.remaining_s() == pytest.approx(587.0)  # 3 settled + 10 still reserved
    assert second.pending_jobs() == ["j2"]


def test_charges_older_than_28_days_drop_out(tmp_path):
    path = str(tmp_path / "b.json")
    clock = _Clock()
    old = BudgetLedger(path, budget_s=600.0, clock=clock)
    old.reserve("j1", 100.0)
    old.settle("j1", 100.0)
    clock.t += WINDOW_S + 1
    fresh = BudgetLedger(path, budget_s=600.0, clock=clock)
    assert fresh.remaining_s() == pytest.approx(600.0)


def test_settle_without_actual_keeps_estimate(tmp_path):
    ledger = BudgetLedger(str(tmp_path / "b.json"), budget_s=600.0, clock=_Clock())
    ledger.reserve("j1", 10.0)
    ledger.settle("j1", None)
    assert ledger.remaining_s() == pytest.approx(590.0)


def test_attached_ibm_id_is_kept_across_restart(tmp_path):
    path = str(tmp_path / "b.json")
    clock = _Clock()
    first = BudgetLedger(path, budget_s=600.0, clock=clock)
    first.reserve("job-1", 10.0)
    first.attach_ibm_id("job-1", "dcklc4sf4m3s73cgd0cg")
    second = BudgetLedger(path, budget_s=600.0, clock=clock)
    assert second.pending_ibm_ids() == {"job-1": "dcklc4sf4m3s73cgd0cg"}


def test_entries_from_before_ibm_ids_still_load(tmp_path):
    import json

    path = tmp_path / "b.json"
    path.write_text(json.dumps({"charges": [], "pending": {"job-old": [1_000_000.0, 10.0]}}))
    ledger = BudgetLedger(str(path), budget_s=600.0, clock=_Clock())
    assert ledger.pending_ibm_ids() == {"job-old": None}
    assert ledger.remaining_s() == pytest.approx(590.0)
