# Changelog

## Unreleased

- Core library: waypoint-assignment problem, QUBO and QAOA encodings, decision gate, asynchronous planner with a classical fallback, IBM QPU budget ledger.
- IBM Quantum backend (job mode) tested against a fake device in CI and on `ibm_fez` (120 jobs, 21–22 Dec 2026).
- ROS 2 node `quantum_planner`, run by the author under ROS 2 Lyrical on WSL2 Ubuntu 26.04. Not yet verified under Jazzy.
- CI: fast suite on every push, slow suite on push, and a ROS 2 build job for Jazzy and Lyrical (not yet verified).
