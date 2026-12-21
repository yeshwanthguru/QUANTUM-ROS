"""End-to-end check of the ROS 2 bridge: publish waypoint requests, read assignments back.

Step 1 (no ROS needed): warm the angle cache for the scenario, so the planner node does not
train inside its timer callback on the first request.

    python3 examples/ros_bridge_check.py --warm-cache

Step 2: start the planner node (terminal 1, ROS sourced as in the install steps):

    ros2 run quantum_ros quantum_planner --ros-args \
        -p backend:=ibm -p ibm_backend_name:=ibm_fez -p batch_duration_s:=1.0 \
        -p ibm_shots:=512 -p ibm_reps:=1

For the simulated backend, use -p backend:=simulated instead and skip step 1.

Step 3: run this client (terminal 2, ROS sourced):

    python3 examples/ros_bridge_check.py --duration 330 --request-every 60

It publishes one waypoint request per interval on /waypoint_request, listens on /assignment,
and records every assignment it receives: whether it is valid, its cost, and the greedy and
optimal costs for the request it answers. Results go to results/ros_bridge_check/.

Limit: /assignment carries no request id, so an assignment that is still in flight from the
previous request, within about 50 ms of a new request, is counted against the new one.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from robot_demo import make_scenario  # noqa: E402  (same scenario as the robot demo)

from quantum_ros.problem import greedy, is_valid, optimum, total_cost  # noqa: E402

OUT = ROOT / "results" / "ros_bridge_check"


def warm_cache(args, scenario):
    from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend

    backend = IBMRuntimeBackend(backend_name=args.ibm_name, shots=args.shots, reps=args.reps)
    for i, (_, _, inst) in enumerate(scenario):
        print(f"caching angles for request {i} (trains once, then instant)...", flush=True)
        backend.precompute(inst)
    print(f"angle cache ready for {len(scenario)} requests; start the planner node now.")


def run_check(args, scenario):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray, Int32MultiArray

    refs = [(inst, total_cost(inst, greedy(inst)), optimum(inst)) for _, _, inst in scenario]
    rows = []
    request_times = []  # wall time each request was published, relative to start

    rclpy.init()

    class Check(Node):
        def __init__(self):
            super().__init__("ros_bridge_check")
            self.pub = self.create_publisher(Float64MultiArray, "waypoint_request", 10)
            self.create_subscription(Int32MultiArray, "assignment", self.on_assignment, 10)
            self.t0 = time.monotonic()
            self.current = -1

        def elapsed(self):
            return time.monotonic() - self.t0

        def publish_request(self, k):
            inst = scenario[k][2]
            msg = Float64MultiArray()
            msg.data = [float(c) for row in inst.costs for c in row]
            self.pub.publish(msg)
            self.current = k
            request_times.append(round(self.elapsed(), 3))
            print(f"t={self.elapsed():7.2f}s  request {k} published", flush=True)

        def on_assignment(self, msg):
            if self.current < 0:
                return
            inst, greedy_cost, opt = refs[self.current]
            assignment = tuple(msg.data)
            valid = is_valid(inst, assignment)
            cost = total_cost(inst, assignment) if valid else None
            rows.append({"t_s": round(self.elapsed(), 3), "request": self.current,
                         "assignment": " ".join(map(str, assignment)), "valid": valid,
                         "cost": None if cost is None else round(cost, 6),
                         "greedy_cost": round(greedy_cost, 6),
                         "optimum_cost": None if opt is None else round(total_cost(inst, opt), 6)})

    node = Check()
    print("waiting for the planner node to subscribe...", flush=True)
    deadline = time.monotonic() + 60
    while node.pub.get_subscription_count() == 0 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    if node.pub.get_subscription_count() == 0:
        node.destroy_node()
        rclpy.shutdown()
        sys.exit("no planner node found on /waypoint_request: start it first")

    next_request, k = 0.0, 0
    while node.elapsed() <= args.duration:
        if k < len(scenario) and node.elapsed() + 1e-9 >= next_request:
            node.publish_request(k)
            k += 1
            next_request += args.request_every
        rclpy.spin_once(node, timeout_sec=0.02)

    node.destroy_node()
    rclpy.shutdown()
    summarise(rows, request_times, args)


def summarise(rows, request_times, args):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["t_s", "request", "assignment", "valid", "cost",
                                               "greedy_cost", "optimum_cost"])
        writer.writeheader()
        writer.writerows(rows)

    per_request = []
    for k, published in enumerate(request_times):
        mine = [r for r in rows if r["request"] == k]
        if not mine:
            per_request.append({"request": k, "published_s": published, "assignments": 0})
            continue
        better = [r for r in mine if r["valid"] and r["cost"] < r["greedy_cost"] - 1e-9]
        per_request.append({
            "request": k,
            "published_s": published,
            "assignments": len(mine),
            "all_valid": all(r["valid"] for r in mine),
            "first_better_than_greedy_s": None if not better
            else round(better[0]["t_s"] - published, 2),
            "final_cost": mine[-1]["cost"],
            "greedy_cost": mine[-1]["greedy_cost"],
            "optimum_cost": mine[-1]["optimum_cost"],
        })

    summary = {
        "duration_s": args.duration,
        "request_every_s": args.request_every,
        "assignments_received": len(rows),
        "all_assignments_valid": all(r["valid"] for r in rows) if rows else None,
        "assignments_better_than_greedy": sum(1 for r in rows if r["valid"]
                                              and r["cost"] < r["greedy_cost"] - 1e-9),
        "assignments_at_optimum": sum(1 for r in rows if r["valid"] and r["optimum_cost"] is not None
                                      and abs(r["cost"] - r["optimum_cost"]) < 1e-9),
        "per_request": per_request,
    }
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to {OUT}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--warm-cache", action="store_true", help="train and cache angles, then exit")
    p.add_argument("--ibm-name", default="ibm_fez")
    p.add_argument("--shots", type=int, default=512)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--requests", type=int, default=5)
    p.add_argument("--duration", type=float, default=330.0)
    p.add_argument("--request-every", type=float, default=60.0)
    args = p.parse_args()

    scenario = make_scenario(args.seed, args.requests)
    if args.warm_cache:
        warm_cache(args, scenario)
    else:
        run_check(args, scenario)


if __name__ == "__main__":
    main()
