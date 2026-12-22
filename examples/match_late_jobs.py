"""Match each planner result to its IBM job by submit time."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from qiskit_ibm_runtime import QiskitRuntimeService

IST = timezone(timedelta(hours=5, minutes=30))
SINCE = datetime(2026, 12, 22, 1, 30, tzinfo=IST)


def as_utc(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


service = QiskitRuntimeService()
jobs = []
for job in service.jobs(limit=200, created_after=SINCE, descending=False):
    ts = job.metrics().get("timestamps") or {}
    created, finished = as_utc(ts.get("created")), as_utc(ts.get("finished"))
    total = (finished - created).total_seconds() if created and finished else None
    jobs.append((job.job_id(), created.timestamp(), total))

for run in sorted(Path("results").glob("replicate_launch_*")):
    log = run / "planner_log.json"
    if not log.exists():
        continue
    for entry in json.loads(log.read_text())["results_log"]:
        sub = entry["submitted_at"]
        ibm_id, created, total = min(jobs, key=lambda j: abs(j[1] - sub))
        print(
            f"{run.name} {entry['job_id']:6s} {entry['outcome']:24s} "
            f"planner_rtt={entry['returned_at'] - sub:5.1f}s  "
            f"ibm={ibm_id} created_gap={created - sub:+5.1f}s "
            f"ibm_total={total if total is None else round(total, 1)}"
        )
