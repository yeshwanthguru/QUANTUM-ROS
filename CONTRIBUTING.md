# Contributing

Thanks for considering a contribution.

## Set up

```
pip install -r requirements.txt
python -m pytest -m "not slow" -q
```

The fast suite needs no network, no IBM token, and no ROS 2. Keep it that way: a new test that needs a QPU or a token belongs behind a marker, not in the fast suite.

## ROS 2

The node is in `quantum_ros/node.py`. To build it, use a ROS 2 install (Jazzy or Lyrical) and `colcon build --packages-select quantum_ros`. CI builds both distributions.

## Adding a backend

A backend is any class with `submit(job_id, instance, now)` and `poll(now)` that matches `quantum_ros/backends/base.py`. See `docs/writing_a_backend.md`.

## Pull requests

- Keep changes small and say which tests you ran.
- Hardware tests must be opt-in. Do not add a test that spends IBM quota on every run.
- Commit messages: short and plain.
