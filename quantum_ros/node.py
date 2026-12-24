"""ROS 2 wrapper around AsyncPlanner.

Tested on ROS 2 Lyrical (Ubuntu 26.04, WSL2): the simulated backend returns the optimal plan
for a 3-robot cost matrix, and the ibm backend has run one request on ibm_fez. The planning
logic lives in planner.py, qaoa.py and the backends, and pytest covers that. This file only
wires it to topics and parameters.

Install note: the package needs a setup.cfg that sends console scripts to lib/quantum_ros,
otherwise `ros2 run` cannot find quantum_planner.

Topics (placeholder types, to be replaced by a custom message package):
  subscribe  ~/waypoint_request  std_msgs/Float64MultiArray  flattened n x n cost matrix
  publish    ~/assignment        std_msgs/Int32MultiArray    current plan, one waypoint per robot

Parameters:
  backend           simulated | qaoa | qaoa_noisy | ibm   (default simulated)
  batch_duration_s  duration T of one batch of robot motion
  queue             parallel | serial
  sim_latency_s     simulated round-trip latency for the local backends
  ibm_backend_name  IBM device name, used only when backend is ibm
  ibm_shots         shots per IBM job (default 512, as in examples/robot_demo.py)
  ibm_reps          QAOA repetitions (default 1); must match the angles already cached

Before starting the node with backend ibm, warm the angle cache for the scenario:
  python3 examples/ros_bridge_check.py --warm-cache
Otherwise the first request trains angles inside the timer callback, which stalls the node.
"""

from quantum_ros.backends.simulator import SimulatedBackend
from quantum_ros.backends.threaded import ThreadedQAOABackend
from quantum_ros.gate import Queue
from quantum_ros.planner import AsyncPlanner
from quantum_ros.problem import Instance


def _instance_from_flat(data, n):
    if n * n != len(data):
        raise ValueError("cost matrix must be n x n")
    return Instance(tuple(tuple(float(data[r * n + w]) for w in range(n)) for r in range(n)))


def make_backend(name: str, latency_s: float, queue: str, ibm_backend_name: str = "",
                 ibm_shots: int = 512, ibm_reps: int = 1):
    if name == "simulated":
        return SimulatedBackend(latency_s=latency_s, queue=queue)
    if name == "qaoa":
        return ThreadedQAOABackend(noisy=False)
    if name == "qaoa_noisy":
        return ThreadedQAOABackend(noisy=True)
    if name == "ibm":
        from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend

        backend = IBMRuntimeBackend(backend_name=ibm_backend_name, shots=ibm_shots, reps=ibm_reps)
        backend.async_submit = True  # submit on a worker thread so the control loop does not stall
        return backend
    raise ValueError(f"unknown backend {name!r}")


def _fallback_from_name(name: str):
    """Classical plan used every control tick. Quantum solvers are refused: a slow solve
    would block the 20 Hz loop."""
    from quantum_ros.problem import greedy
    from quantum_ros.solvers import get_solver

    if name == "greedy":
        return greedy
    if name.startswith("qaoa"):
        raise ValueError(f"fallback_solver {name!r} is quantum; the fallback must be classical")
    solver = get_solver(name)
    return lambda instance: solver.solve(instance, seed=0) or greedy(instance)


def _write_log(planner, out_path=None):
    """Write the planner's per-result log and solve timings to results/planner_log.json."""
    import json
    from pathlib import Path

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    path = out_path or (out_dir / "planner_log.json")
    path.write_text(json.dumps({
        "late_results": planner.late_results,
        "results_log": planner.results_log,
        "job_timings": getattr(planner.backend, "job_timings", []),
    }, indent=2, default=str))
    return path.resolve()


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray, Int32MultiArray

    class QuantumPlannerNode(Node):
        def __init__(self):
            super().__init__("quantum_planner")
            self.declare_parameter("backend", "simulated")
            self.declare_parameter("batch_duration_s", 1.0)
            self.declare_parameter("queue", "parallel")
            self.declare_parameter("sim_latency_s", 0.5)
            self.declare_parameter("ibm_backend_name", "")
            self.declare_parameter("ibm_shots", 512)
            self.declare_parameter("ibm_reps", 1)
            self.declare_parameter("fallback_solver", "greedy")
            self.declare_parameter("warm_start", False)
            queue = Queue(self.get_parameter("queue").value)
            backend = make_backend(
                self.get_parameter("backend").value,
                self.get_parameter("sim_latency_s").value,
                queue.value,
                self.get_parameter("ibm_backend_name").value,
                ibm_shots=self.get_parameter("ibm_shots").value,
                ibm_reps=self.get_parameter("ibm_reps").value,
            )
            fallback = _fallback_from_name(self.get_parameter("fallback_solver").value)
            self.planner = AsyncPlanner(backend, batch_duration_s=self.get_parameter("batch_duration_s").value,
                                        queue=queue, fallback=fallback,
                                        warm_start=bool(self.get_parameter("warm_start").value))
            self.pub = self.create_publisher(Int32MultiArray, "assignment", 10)
            self.create_subscription(Float64MultiArray, "waypoint_request", self._on_request, 10)
            self.create_timer(0.05, self._on_tick)  # 20 Hz control tick
            self._n = 0

        def _now(self) -> float:
            return self.get_clock().now().nanoseconds * 1e-9

        def _on_request(self, msg):
            n = int(round(len(msg.data) ** 0.5))
            self._n = n
            self.planner.request(_instance_from_flat(msg.data, n), now=self._now())

        def _on_tick(self):
            if self._n == 0:
                return
            before = len(self.planner.results_log)
            plan = self.planner.tick(now=self._now())
            out = Int32MultiArray()
            out.data = list(plan.assignment)
            self.pub.publish(out)
            if len(self.planner.results_log) != before:
                _write_log(self.planner)  # save after each result, so a killed node keeps its data

    rclpy.init(args=args)
    node = QuantumPlannerNode()
    try:
        rclpy.spin(node)
    finally:
        import json
        from pathlib import Path as _Path

        backend = node.planner.backend
        if hasattr(backend, "shutdown"):
            for rec in backend.shutdown(wait_s=30.0):
                node.planner.late_results.append(rec["job_id"])
                node.planner.results_log.append(rec)
        late = node.planner.late_results
        log = node.planner.results_log
        print(f"late results: {len(late)}", flush=True)
        for entry in log:
            print(f"result: {entry}", flush=True)
        out_dir = _Path("results")
        out_dir.mkdir(exist_ok=True)
        (out_dir / "planner_log.json").write_text(
            json.dumps({"late_results": late, "results_log": log, "job_timings": getattr(node.planner.backend, "job_timings", [])}, indent=2, default=str)
        )
        print(f"planner log written to {(out_dir / 'planner_log.json').resolve()}", flush=True)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
