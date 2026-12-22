"""Inspect recent IBM Quantum jobs: backend, status, queue/execution timing, raw result.

Run from the quantum-ros repo:
    python3 examples/inspect_jobs.py > results/ros_bridge_check/job_report.txt
"""

from datetime import datetime, timezone

from qiskit_ibm_runtime import QiskitRuntimeService

# 11:00 PM IST on 12/21/26 is 17:30 UTC. Start a little earlier to be safe.
SINCE = datetime(2026, 12, 22, 15, 28, tzinfo=timezone.utc)


def parse_ts(value):
    """Metrics timestamps may be ISO strings or datetimes depending on the version."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def secs(a, b):
    if a is None or b is None:
        return None
    return (b - a).total_seconds()


def fmt(x):
    return f"{x:.1f}s" if x is not None else "n/a"


def main():
    service = QiskitRuntimeService()
    jobs = service.jobs(limit=50, created_after=SINCE, descending=False)

    for job in jobs:
        m = job.metrics()
        ts = m.get("timestamps", {}) or {}
        created = parse_ts(ts.get("created"))
        running = parse_ts(ts.get("running"))
        finished = parse_ts(ts.get("finished"))

        queue_s = secs(created, running)
        exec_s = secs(running, finished)
        total_s = secs(created, finished)

        print(f"\n{job.job_id()}")
        print(f"  backend:   {job.backend().name}")
        print(f"  status:    {job.status()}")
        print(f"  created:   {created}")
        print(f"  queue:     {fmt(queue_s)}")
        print(f"  execution: {fmt(exec_s)}")
        print(f"  total:     {fmt(total_s)}")

        try:
            result = job.result()
            print(f"  result type: {type(result).__name__}")
            print(f"  raw result:  {result}")
        except Exception as e:  # keep going if one job failed
            print(f"  result error: {e}")


if __name__ == "__main__":
    main()
