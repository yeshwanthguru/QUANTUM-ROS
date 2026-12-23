"""Replay measured hardware job times through the latency gate's decision rule.

Reads results/hardware_2122dec/jobs_summary.csv (no QPU time used) and, for each batch
duration T, reports the share of jobs that finish within one batch, the share that the
rule would allow to block (L/T <= 0.15), and the lookahead depth D = ceil(L/T) needed
for asynchronous operation.

    python3 examples/replay_gate.py
"""
import csv
import math
import statistics as st
from pathlib import Path

CSV = Path(__file__).resolve().parents[1] / "results" / "hardware_2122dec" / "jobs_summary.csv"
BLOCKING_THRESHOLD = 0.15  # quantum_ros/gate.py
BATCH_DURATIONS = [0.5, 1.0, 2.0, 3.3, 5.0, 10.0, 30.0]


def main():
    rows = list(csv.DictReader(open(CSV)))
    L = [float(r["total_s"]) for r in rows]
    p90 = sorted(L)[int(0.9 * len(L)) - 1]
    print(f"n={len(L)} L median={st.median(L):.2f}s p90={p90:.2f}s max={max(L):.2f}s")
    print(f"{'T(s)':>5} {'L<=T':>7} {'L<=0.15T':>9} {'D med':>6} {'D p90':>6} {'D max':>6}")
    for T in BATCH_DURATIONS:
        le = sum(l <= T for l in L) / len(L)
        blk = sum(l <= BLOCKING_THRESHOLD * T for l in L) / len(L)
        D = sorted(math.ceil(l / T) for l in L)
        print(f"{T:5.1f} {100*le:6.1f}% {100*blk:8.1f}% {D[len(D)//2]:6d} "
              f"{D[int(0.9*len(D))-1]:6d} {D[-1]:6d}")


if __name__ == "__main__":
    main()
