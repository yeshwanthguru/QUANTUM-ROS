# Writing a backend

A backend runs a QAOA job on some quantum service without blocking the control loop.

## Interface

From `quantum_ros/backends/base.py`:

- `submit(job_id, instance, now)` starts a job at clock time `now`. It must not block.
- `poll(now)` returns every `Result` whose job is finished by `now`.

A `Result` holds the job id, the sampled assignments (best first), and the clock time they became available. The planner measures latency from `submit` to the `Result`.

## Rules

1. Never block in `submit`. Queue work and return.
2. Charge the budget before submitting, through `BudgetLedger`, so a refused call falls back to the classical plan.
3. Report latency honestly: the planner uses the time between `submit` and the `Result`, so a backend that hides queue time will make the gate too optimistic.
4. Test on a fake device first, with no token and no QPU (see `tests/test_ibm_backend.py` for the pattern).

## Test checklist

- submit and poll with a fake device, returning results after a delay;
- a refused budget charge leaves no job pending;
- `poll` returns each result once.
