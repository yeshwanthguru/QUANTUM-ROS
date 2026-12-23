"""Figures, bootstrap CIs and greedy timing for the QMI validation paper.

Reads results/hardware_2122dec/jobs_summary.csv (no QPU time). Writes:
  results/hardware_2122dec/figures/*.pdf
  results/hardware_2122dec/stats.json
Greedy timing uses the robot demo's scenario generator (make_scenario(2, 5)), 3 robots.

    python3 examples/paper_figures.py
"""
import csv
import json
import math
import random
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from robot_demo import make_scenario  # noqa: E402
from quantum_ros.problem import greedy  # noqa: E402

OUT = ROOT / "results" / "hardware_2122dec"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(2026)
B = 10000
BLOCK = 0.15


def boot_ci(x, stat, n=B):
    x = np.asarray(x, float)
    vals = [stat(RNG.choice(x, size=len(x), replace=True)) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def pct(x, q):
    return float(np.percentile(np.asarray(x, float), q))


rows = list(csv.DictReader(open(OUT / "jobs_summary.csv")))
L = np.array([float(r["total_s"]) for r in rows])
Q = np.array([float(r["queue_s"]) for r in rows])
E = np.array([float(r["exec_s"]) for r in rows])
shots = np.array([int(r["shots_requested"]) for r in rows])
valid = np.array([int(r["valid_shots"]) / int(r["shots_requested"]) for r in rows])

stats = {"n_jobs": len(L)}
for name, x in [("total", L), ("queue", Q), ("exec", E)]:
    stats[name] = {
        "median": float(np.median(x)),
        "median_ci95": boot_ci(x, np.median),
        "p90": pct(x, 90),
        "p90_ci95": boot_ci(x, lambda v: np.percentile(v, 90)),
        "max": float(x.max()),
    }
stats["valid_fraction"] = {"median": float(np.median(valid)), "median_ci95": boot_ci(valid, np.median)}
stats["frac_total_gt_10s"] = {"value": float((L > 10).mean()), "ci95": boot_ci((L > 10).astype(float), np.mean)}
stats["frac_total_gt_60s"] = {"value": float((L > 60).mean()), "ci95": boot_ci((L > 60).astype(float), np.mean)}

# Replay: blocking share vs T, with CI for the share of jobs with L <= T
Ts = np.array([1.0, 3.3, 5.0, 10.0, 30.0, 60.0])
le = np.array([(L <= T).mean() for T in Ts])
le_ci = [boot_ci((L <= T).astype(float), np.mean) for T in Ts]
blk = np.array([(L <= BLOCK * T).mean() for T in Ts])
stats["replay"] = {str(T): {"finish_within_T": float(a), "block_ok": float(b)}
                   for T, a, b in zip(Ts, le, blk)}

# Figure 1: ECDF of queue, execution and total time
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for x, lab, c in [(Q, "queue", "tab:blue"), (E, "execution", "tab:orange"), (L, "total", "k")]:
    s = np.sort(x)
    ax.step(s, np.arange(1, len(s) + 1) / len(s), where="post", label=lab, color=c)
ax.set_xscale("log")
ax.set_xlabel("seconds (log scale)")
ax.set_ylabel("fraction of jobs")
ax.axhline(0.9, ls=":", c="grey", lw=0.8)
ax.legend(frameon=False)
ax.set_title("ibm_fez, 120 jobs, 21--22 Dec 2026")
fig.tight_layout()
fig.savefig(FIG / "fig_ecdf_latency.pdf")

# Figure 2: feasible-shot fraction per job
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.hist(valid * 100, bins=25, color="tab:green", edgecolor="white")
ax.set_xlabel("feasible shots per job (%)")
ax.set_ylabel("jobs")
ax.set_title("One-hot feasibility, 120 jobs")
fig.tight_layout()
fig.savefig(FIG / "fig_feasibility.pdf")

# Figure 3: replay of the blocking rule vs batch duration
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.plot(Ts, le * 100, "o-", label="job finishes within one batch (L ≤ T)")
ax.plot(Ts, blk * 100, "s--", label="blocking allowed (L ≤ 0.15 T)")
ax.set_xscale("log")
ax.set_xlabel("batch duration T (s, log scale)")
ax.set_ylabel("share of jobs (%)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig_replay.pdf")

# Greedy planner timing on the robot-demo scenario (3 robots, 5 requests)
scen = make_scenario(2, 5)
times = []
for _ in range(200):
    for _, _, inst in scen:
        t0 = time.perf_counter()
        greedy(inst)
        times.append((time.perf_counter() - t0) * 1e3)
stats["greedy_ms"] = {"median": float(np.median(times)), "p99": pct(times, 99),
                      "max": float(max(times)), "n_calls": len(times)}

with open(OUT / "stats.json", "w") as f:
    json.dump(stats, f, indent=2)
print(json.dumps(stats, indent=2))
