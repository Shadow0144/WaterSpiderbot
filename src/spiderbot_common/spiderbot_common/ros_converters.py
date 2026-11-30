"""Converter functions to translate between ROS types and Python."""

from typing import Protocol

from geometry_msgs.msg import Point
from geometry_msgs.msg import Quaternion
from geometry_msgs.msg import Vector3

import mujoco
from mujoco import MjData
from mujoco import MjModel
from mujoco import MjSpec

from nav_msgs.msg import Odometry

import numpy as np

from spiderbot_interfaces.msg import LegDescription
from spiderbot_interfaces.msg import LegPose
from spiderbot_interfaces.msg import LegTargets
from spiderbot_interfaces.msg import SpiderbotPose
from spiderbot_interfaces.msg import SpiderbotTargetPose
from spiderbot_interfaces.srv import GetSpiderbotDescription

from .spider_leg import SpiderLeg


class MuJoCoBodyView(Protocol):
    """Protocol for typing hinting for MuJoCo body view."""

    xpos: np.ndarray
    xquat: np.ndarray
    xmat: np.ndarray
    cvel: np.ndarray


def convert_list_to_vector3(
        to_convert: list[float]
        ) -> Vector3:
    """Convert a Python list to a geometry_msg Vector3."""
    vector3 = Vector3(
        x=to_convert[0],
        y=to_convert[1],
        z=to_convert[2]
    )
    return vector3


def convert_vector3_to_list(
        to_convert: Vector3
        ) -> list[float]:
    """Convert a geometry_msg Vector3 to a Python list."""
    return [to_convert.x, to_convert.y, to_convert.z]


def create_odometry(body: MuJoCoBodyView) -> Odometry:
    """Construct an Odometry message."""
    message = Odometry()
    message.pose.pose.position = Point(
        x=float(body.xpos[0]),
        y=float(body.xpos[1]),
        z=float(body.xpos[2])
    )
    # MuJoCo w,x,y,z -> ROS2 x,y,z,w
    message.pose.pose.orientation = Quaternion(
        x=float(body.xquat[1]),
        y=float(body.xquat[2]),
        z=float(body.xquat[3]),
        w=float(body.xquat[0])
    )
    # Transform the velocities into local space
    rotation = np.array(body.xmat).reshape(3, 3)
    lin_vel_world = np.array([body.cvel[3], body.cvel[4], body.cvel[5]])
    ang_vel_world = np.array([body.cvel[0], body.cvel[1], body.cvel[2]])
    lin_vel_body = rotation.T @ lin_vel_world
    ang_vel_body = rotation.T @ ang_vel_world
    message.twist.twist.linear = Vector3(
        x=float(lin_vel_body[0]),
        y=float(lin_vel_body[1]),
        z=float(lin_vel_body[2])
    )
    message.twist.twist.angular = Vector3(
        x=float(ang_vel_body[0]),
        y=float(ang_vel_body[1]),
        z=float(ang_vel_body[2])
    )
    return message


def construct_leg_pose(
        leg: SpiderLeg,
        leg_name: str
        ) -> LegPose:
    """Construct a LegPose message."""
    qposes = leg.get_qposes()
    qvels = leg.get_qvels()
    leg_pose = LegPose()
    leg_pose.leg_name = leg_name
    leg_pose.coxa_qpos = qposes[0]
    leg_pose.femur_qpos = qposes[1]
    leg_pose.tibia_qpos = qposes[2]
    leg_pose.tarsus_qpos = qposes[3]
    leg_pose.coxa_qvel = qvels[0]
    leg_pose.femur_qvel = qvels[1]
    leg_pose.tibia_qvel = qvels[2]
    leg_pose.tarsus_qvel = qvels[3]
    return leg_pose


def construct_spiderbot_pose(
        timestamp: float,
        body: MuJoCoBodyView,
        tendon_slide_action: float,
        leg_names: list[str],
        legs: list[SpiderLeg],
        normalized_torque: float
        ) -> SpiderbotPose:
    """Construct a SpiderbotPose message."""
    message = SpiderbotPose()
    message.timestamp = timestamp
    message.body_odometry = create_odometry(
        body
    )
    message.tendon_slide_action = tendon_slide_action
    leg_poses = []
    for leg_name in leg_names:
        leg_poses.append(construct_leg_pose(
            legs[leg_name], leg_name
        ))
    message.leg_poses = leg_poses
    message.normalized_torque = normalized_torque
    return message


def construct_target_pose_from_legs(
        timestamp: float,
        leg_names: list[str],
        legs: list[SpiderLeg]
        ) -> SpiderbotTargetPose:
    """Construct a SpiderbotTargetPose message from legs."""
    message = SpiderbotTargetPose()
    message.timestamp = timestamp
    leg_poses = []
    leg_poses = []
    for leg_name in leg_names:
        leg_poses.append(construct_leg_pose(
            legs[leg_name], leg_name
        ))
    message.leg_poses = leg_poses
    return message


def construct_target_pose(
        timestamp: float,
        actions_normalized: bool,
        tendon_slide_action: float,
        leg_names: list[str],
        target_qposes: dict[str, list[float]]
        ) -> SpiderbotTargetPose:
    """Construct a SpiderbotTargetPose message from target angles."""
    message = SpiderbotTargetPose()
    message.timestamp = timestamp
    message.actions_normalized = actions_normalized
    message.tendon_slide_action = tendon_slide_action
    leg_poses = []
    for leg_name in leg_names:
        qposes = target_qposes[leg_name]
        leg_pose = LegPose()
        # Only set the name and qposes
        leg_pose.leg_name = leg_name
        leg_pose.coxa_qpos = qposes[0]
        leg_pose.femur_qpos = qposes[1]
        leg_pose.tibia_qpos = qposes[2]
        leg_pose.tarsus_qpos = qposes[3]
        leg_poses.append(leg_pose)
    message.leg_poses = leg_poses
    return message


def construct_leg_targets(
        timestamp: float,
        leg_names: list[str],
        target_points: dict[str, list[float]]
        ) -> LegTargets:
    """Construct a LegTargets message."""
    message = LegTargets()
    message.timestamp = timestamp
    leg_targets = []
    for leg_name in leg_names:
        current_target = (
            target_points[leg_name]
        )
        leg_target = convert_list_to_vector3(current_target)
        leg_targets.append(leg_target)
    message.leg_targets = leg_targets
    return message


def convert_spiderbot_description_to_lists(
        spiderbot_description: GetSpiderbotDescription.Response
        ) -> tuple[list[LegDescription], list[str], dict[str, list[float]]]:
    """Convert a SpiderbotDescription message into Python lists."""
    leg_descriptions = (
        spiderbot_description.leg_descriptions
    )
    leg_names = [
        leg_description.leg_name
        for leg_description in leg_descriptions
    ]
    segment_lengths_per_leg = {}
    for i, leg_name in enumerate(leg_names):
        segment_lengths_per_leg[leg_name] = (
            leg_descriptions[i].segment_lengths
        )
    return (leg_descriptions, leg_names, segment_lengths_per_leg)


def convert_spiderbot_description_to_variables(
        spiderbot_description: GetSpiderbotDescription.Response
        ) -> tuple[
            list[LegDescription],
            list[str],
            dict[str, list[float]],
            MjSpec,
            MjModel,
            MjData,
            MuJoCoBodyView,
            dict[str, list[SpiderLeg]]
            ]:
    """Convert a Spiderbot Description to various variables."""
    leg_descriptions, leg_names, segment_lengths_per_leg = (
        convert_spiderbot_description_to_lists(
            spiderbot_description
        )
    )

    spec = mujoco.MjSpec.from_string(
        spiderbot_description.spec_xml
    )
    spec.compiler.meshdir = spiderbot_description.mesh_dir
    spec.compiler.texturedir = spiderbot_description.texture_dir
    model = spec.compile()
    data = mujoco.MjData(model)

    body = data.body('cephalothorax')
    legs = {}
    for leg_name in leg_names:
        legs[leg_name] = SpiderLeg(
            leg_name,
            segment_lengths_per_leg[leg_name],
            model,
            data
        )

    return (
        leg_descriptions,
        leg_names,
        segment_lengths_per_leg,
        spec,
        model,
        data,
        body,
        legs
    )
