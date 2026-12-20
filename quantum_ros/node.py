"""ROS 2 wrapper around AsyncPlanner.

NOT TESTED: this workspace has no ROS 2 install. The logic lives in planner.py and is
covered by pytest. This file only wires it to topics. It needs a ROS 2 run to verify.

Topics (placeholder types, to be replaced by a custom message package):
  subscribe  ~/waypoint_request  std_msgs/Float64MultiArray  flattened n x n cost matrix
  publish    ~/assignment        std_msgs/Int32MultiArray    current plan, one waypoint per robot
"""

from quantum_ros.backends.simulator import SimulatedBackend
from quantum_ros.gate import Queue
from quantum_ros.planner import AsyncPlanner
from quantum_ros.problem import Instance


def _instance_from_flat(data, n):
    if n * n != len(data):
        raise ValueError("cost matrix must be n x n")
    return Instance(tuple(tuple(float(data[r * n + w]) for w in range(n)) for r in range(n)))


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray, Int32MultiArray

    class QuantumPlannerNode(Node):
        def __init__(self):
            super().__init__("quantum_planner")
            self.declare_parameter("batch_duration_s", 1.0)
            self.declare_parameter("queue", "parallel")
            self.declare_parameter("sim_latency_s", 0.5)
            batch = self.get_parameter("batch_duration_s").value
            queue = Queue(self.get_parameter("queue").value)
            # Simulator only for now. A cloud backend implements the same QuantumBackend interface.
            backend = SimulatedBackend(latency_s=self.get_parameter("sim_latency_s").value, queue=queue.value)
            self.planner = AsyncPlanner(backend, batch_duration_s=batch, queue=queue)
            self.pub = self.create_publisher(Int32MultiArray, "assignment", 10)
            self.create_subscription(Float64MultiArray, "waypoint_request", self._on_request, 10)
            self.create_timer(0.05, self._on_tick)  # 20 Hz control tick
            self._n = 0

        def _on_request(self, msg):
            n = int(round(len(msg.data) ** 0.5))
            instance = _instance_from_flat(msg.data, n)
            self._n = n
            self.planner.request(instance, now=self.get_clock().now().nanoseconds * 1e-9)

        def _on_tick(self):
            if self._n == 0:
                return
            plan = self.planner.tick(now=self.get_clock().now().nanoseconds * 1e-9)
            out = Int32MultiArray()
            out.data = list(plan.assignment)
            self.pub.publish(out)

    rclpy.init(args=args)
    node = QuantumPlannerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
