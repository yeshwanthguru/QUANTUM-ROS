import pytest

from quantum_ros.gate import BLOCKING_THRESHOLD, Mode, Queue, decide


def test_low_latency_allows_blocking():
    # L/T = 0.06, below the 15% threshold: blocking is tolerable
    assert decide(0.2, 3.3, Queue.PARALLEL).mode is Mode.BLOCKING


def test_threshold_boundary_still_blocks():
    assert decide(BLOCKING_THRESHOLD * 2.0, 2.0, Queue.PARALLEL).mode is Mode.BLOCKING


def test_above_threshold_runs_async_with_lookahead():
    # Paper worked example: L = 10 s, T = 3.3 s, parallel queue -> async with D >= 4
    d = decide(10.0, 3.3, Queue.PARALLEL)
    assert d.mode is Mode.ASYNC
    assert d.lookahead == 4


def test_serial_queue_skips_when_latency_exceeds_batch():
    d = decide(10.0, 3.3, Queue.SERIAL)
    assert d.mode is Mode.SKIP
    assert d.lookahead == 0


def test_serial_queue_at_exact_batch_duration_skips():
    assert decide(3.3, 3.3, Queue.SERIAL).mode is Mode.SKIP


def test_serial_queue_below_batch_duration_runs_async():
    d = decide(2.0, 3.3, Queue.SERIAL)
    assert d.mode is Mode.ASYNC


@pytest.mark.parametrize("latency, duration", [(-1.0, 1.0), (1.0, 0.0), (1.0, -2.0)])
def test_invalid_inputs_rejected(latency, duration):
    with pytest.raises(ValueError):
        decide(latency, duration, Queue.PARALLEL)
