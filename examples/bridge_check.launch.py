"""One-command bridge check: warm the angle cache, start the planner, run the client, stop.

    ros2 launch examples/bridge_check.launch.py batch_duration_s:=15.0 shots:=512
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    batch = LaunchConfiguration("batch_duration_s")
    shots = LaunchConfiguration("shots")
    reps = LaunchConfiguration("reps")
    ibm_name = LaunchConfiguration("ibm_name")
    duration = LaunchConfiguration("duration")
    every = LaunchConfiguration("request_every")

    args = [
        DeclareLaunchArgument("batch_duration_s", default_value="1.0"),
        DeclareLaunchArgument("shots", default_value="512"),
        DeclareLaunchArgument("reps", default_value="1"),
        DeclareLaunchArgument("ibm_name", default_value="ibm_fez"),
        DeclareLaunchArgument("duration", default_value="330.0"),
        DeclareLaunchArgument("request_every", default_value="60.0"),
    ]

    # 1. Warm the angle cache with the same shots, reps, and backend as the planner.
    warm = ExecuteProcess(
        cmd=["python3", "examples/ros_bridge_check.py", "--warm-cache",
             "--ibm-name", ibm_name, "--shots", shots, "--reps", reps],
        output="screen",
    )

    # 2. Planner node, started only after the cache is warm.
    planner = Node(
        package="quantum_ros",
        executable="quantum_planner",
        name="quantum_planner",
        output="screen",
        parameters=[{
            "backend": "ibm",
            "ibm_backend_name": ibm_name,
            "batch_duration_s": batch,
            "ibm_shots": shots,
            "ibm_reps": reps,
        }],
    )

    # 3. Client, started with the planner.
    client = ExecuteProcess(
        cmd=["python3", "examples/ros_bridge_check.py",
             "--duration", duration, "--request-every", every,
             "--shots", shots, "--reps", reps, "--ibm-name", ibm_name],
        output="screen",
    )

    return LaunchDescription(args + [
        warm,
        RegisterEventHandler(OnProcessExit(
            target_action=warm,
            on_exit=[planner, client],
        )),
        # 4. When the client finishes, shut the planner down too.
        RegisterEventHandler(OnProcessExit(
            target_action=client,
            on_exit=[EmitEvent(event=Shutdown())],
        )),
    ])
