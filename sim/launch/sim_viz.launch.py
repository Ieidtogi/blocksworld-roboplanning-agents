"""RViz view of the simulation: robot_state_publisher on the arm + AgileX gripper model
(arm_model:=piper by default; match config arm.model), and RViz
with config/rviz/sim.rviz. Every topic is under /sim/ (joint states, robot_description, tf,
tf_static), so nothing mixes with a real arm's ROS graph. Run it with scripts/sim_viz.sh.
joint_states:=/feedback/joint_states shows the real arm instead: that only subscribes to its feedback.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

REPO = Path(__file__).resolve().parent.parent
TF_REMAPS = [("/tf", "/sim/tf"), ("/tf_static", "/sim/tf_static")]


def _nodes(context):
    arm_model = LaunchConfiguration("arm_model").perform(context)
    joint_states = LaunchConfiguration("joint_states").perform(context)
    model = (get_package_share_path("agx_arm_description") / "agx_arm_urdf" / arm_model / "urdf"
             / f"{arm_model}_with_gripper_description.xacro")
    description = ParameterValue(Command(["xacro ", str(model)]), value_type=str)
    robot_state_publisher = Node(
        package="robot_state_publisher", executable="robot_state_publisher", name="sim_robot_state_publisher",
        parameters=[{"robot_description": description}],
        remappings=[("joint_states", joint_states),
                    ("robot_description", "/sim/robot_description"), *TF_REMAPS])
    rviz = Node(
        package="rviz2", executable="rviz2", name="sim_rviz", output="screen",
        arguments=["-d", str(REPO / "config" / "rviz" / "sim.rviz")], remappings=TF_REMAPS)
    return [robot_state_publisher, rviz]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("arm_model", default_value="piper",
                              choices=["piper", "piper_h", "piper_l", "piper_x"],
                              description="agx_arm_urdf model; match config arm.model"),
        DeclareLaunchArgument("joint_states", default_value="/sim/feedback/joint_states",
                              description="joint state topic to show"),
        OpaqueFunction(function=_nodes),
    ])
