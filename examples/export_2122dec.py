"""Export the 21-22 Dec 2026 IBM jobs listed in ~/groups_2122dec.tsv.

Read-only: fetches stored job metadata and counts. Uses no QPU time.
Writes results/hardware_2122dec/jobs_summary.csv and one counts JSON per job.
Assumes the scenario is make_scenario(2, 5), as in the run 11 analysis.
"""
import csv, datetime as dt, json, os, sys
sys.path.insert(0, "."); sys.path.insert(0, "examples")
from qiskit_ibm_runtime import QiskitRuntimeService
from quantum_ros.qubo import decode, bits_from_bitstring
from quantum_ros.problem import is_valid, optimum, total_cost
from robot_demo import make_scenario

OUT = "results/hardware_2122dec"
os.makedirs(os.path.join(OUT, "counts"), exist_ok=True)

def parse(ts):
    return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))

scen = make_scenario(2, 5)
insts = [s[2] for s in scen]
opts = [tuple(optimum(i)) for i in insts]
NT = len(insts[0].costs[0]); NB = len(insts[0].costs) * NT

jobs = []
with open(os.path.expanduser("~/groups_2122dec.tsv")) as f:
    rd = csv.reader(f, delimiter="\t"); next(rd)
    for r in rd:
        jobs.append((r[0], r[1], int(r[2])))
jobs.sort()

svc = QiskitRuntimeService()
cols = ["created_utc", "job_id", "shots_requested", "backend", "status",
        "queue_s", "exec_s", "total_s", "distinct_bitstrings", "valid_shots"]
cols += [f"best_valid_inst{k}" for k in range(5)]
cols += [f"exact_opt_hits_inst{k}" for k in range(5)]
cols += ["error"]

with open(os.path.join(OUT, "jobs_summary.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    for created, jid, shots in jobs:
        row = {c: "" for c in cols}
        row.update(created_utc=created, job_id=jid, shots_requested=shots)
        try:
            job = svc.job(jid)
            row["status"] = str(job.status())
            row["backend"] = job.backend().name
            ts = job.metrics()["timestamps"]
            c, r_, fin = parse(ts["created"]), parse(ts["running"]), parse(ts["finished"])
            row["queue_s"] = round((r_ - c).total_seconds(), 2)
            row["exec_s"] = round((fin - r_).total_seconds(), 2)
            row["total_s"] = round((fin - c).total_seconds(), 2)
            counts = job.result()[0].data.meas.get_counts()
            with open(os.path.join(OUT, "counts", f"{jid}.json"), "w") as cj:
                json.dump(counts, cj)
            row["distinct_bitstrings"] = len(counts)
            best = [None] * 5; hits = [0] * 5; valid = 0
            for bs, n in counts.items():
                a = decode(bits_from_bitstring(bs, NB), NT)
                if a is None or not is_valid(insts[0], a):
                    continue
                valid += n
                for k in range(5):
                    cost = total_cost(insts[k], a)
                    if best[k] is None or cost < best[k]:
                        best[k] = cost
                    if tuple(a) == opts[k]:
                        hits[k] += n
            row["valid_shots"] = valid
            for k in range(5):
                row[f"best_valid_inst{k}"] = "" if best[k] is None else round(best[k], 4)
                row[f"exact_opt_hits_inst{k}"] = hits[k]
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"[:200]
        w.writerow([row[c] for c in cols])
        print(created, jid, row["status"], row["error"] or "ok")
print("wrote", os.path.join(OUT, "jobs_summary.csv"))
