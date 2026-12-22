import threading
import pytest
from quantum_ros.backends.budget import BudgetLedger


def test_concurrent_reserve_and_settle_keep_totals(tmp_path):
    led = BudgetLedger(str(tmp_path / "ledger.json"), budget_s=1e9)

    def worker(prefix):
        for i in range(200):
            key = f"{prefix}-{i}"
            led.reserve(key, 1.0)
            led.settle(key, 1.0)

    threads = [threading.Thread(target=worker, args=(p,)) for p in "ab"]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert led.pending_jobs() == []
    assert led.used_s() == pytest.approx(400.0)
