"""Extra data plots for the 120 hardware jobs (no QPU time).

Writes results/hardware_2122dec/figures/fig_timeline.pdf, fig_queue_vs_exec.pdf,
fig_opt_hits.pdf.

    python3 examples/data_plots.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "results" / "hardware_2122dec"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(open(OUT / "jobs_summary.csv")))
rows.sort(key=lambda r: r["created_utc"])
total = [float(r["total_s"]) for r in rows]
queue = [float(r["queue_s"]) for r in rows]
exec_ = [float(r["exec_s"]) for r in rows]
shots = [int(r["shots_requested"]) for r in rows]
colors = ["tab:blue" if s == 512 else "tab:orange" for s in shots]

# Timeline: total time per job in submission order
fig, ax = plt.subplots(figsize=(6.2, 3.2))
ax.scatter(range(len(total)), total, c=colors, s=14)
ax.set_yscale("log")
ax.set_xlabel("job (submission order)")
ax.set_ylabel("total time (s, log)")
ax.axhline(10, ls=":", c="grey", lw=0.8)
ax.set_title("Per-job total time; blue 512 shots, orange 1024")
fig.tight_layout()
fig.savefig(FIG / "fig_timeline.pdf")

# Queue vs execution
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.scatter(queue, exec_, c=colors, s=14)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("queue time (s, log)")
ax.set_ylabel("execution time (s, log)")
ax.set_title("Queue against execution, 120 jobs")
fig.tight_layout()
fig.savefig(FIG / "fig_queue_vs_exec.pdf")

# Optimum hits per instance (fraction of shots that hit the optimum, summed over jobs)
K = 5
hits = [[0] * K for _ in range(1)]
sh = [0] * K
for r in rows:
    for k in range(K):
        h = int(r[f"exact_opt_hits_inst{k}"])
        hits[0][k] += h
        sh[k] += int(r["shots_requested"])
frac = [100 * hits[0][k] / sh[k] for k in range(K)]
fig, ax = plt.subplots(figsize=(4.8, 2.8))
ax.bar([f"inst {k}" for k in range(K)], frac, color="tab:purple")
ax.set_ylabel("optimum shots (% of all shots)")
ax.set_title("Optimum sampling per instance, all 120 jobs")
fig.tight_layout()
fig.savefig(FIG / "fig_opt_hits.pdf")

print({"jobs": len(rows), "opt_hit_percent": [round(x, 2) for x in frac]})
