"""A simulated Spiderbot for the simuation."""

import math

import mujoco
from mujoco import MjData
from mujoco import MjModel

import numpy as np

from spiderbot_common import (
    SpiderLeg,
    construct_spiderbot_pose,
    convert_vector3_to_list
)

from spiderbot_interfaces.msg import LegTargets
from spiderbot_interfaces.msg import LocomotionTarget
from spiderbot_interfaces.msg import SpiderbotPose
from spiderbot_interfaces.msg import SpiderbotTargetPose
from spiderbot_interfaces.srv import GetSpiderbotDescription
from spiderbot_interfaces.srv import GetWorldDescription


class SimulatedSpiderbot():
    """Simulated Spiderbot in a simulated world."""

    def __init__(
            self,
            topic_prefix: str,
            world_description: GetWorldDescription.Response,
            spiderbot_description: GetSpiderbotDescription.Response
            ) -> None:
        """Initialize the Spiderbot."""
        self._topic_prefix = topic_prefix
        self._world_description = world_description
        self._spiderbot_description = spiderbot_description

        if not self._topic_prefix:
            self._topic_prefix = '/'

        world_spec = mujoco.MjSpec.from_string(
            self._world_description.spec_xml
        )
        spiderbot_spec = mujoco.MjSpec.from_string(
            self._spiderbot_description.spec_xml
        )
        attachment_frame = world_spec.worldbody.add_frame()
        world_spec.attach(
            spiderbot_spec,
            frame=attachment_frame,
            prefix=self._topic_prefix
        )

        world_spec.compiler.meshdir = self._world_description.mesh_dir
        world_spec.compiler.texturedir = self._world_description.texture_dir
        self._model = world_spec.compile()
        self._data = mujoco.MjData(self._model)

        self._body = self._data.body(f'{self._topic_prefix}cephalothorax')

        self._servo_tendon_actuator_id = self._model.actuator(
            f'{self._topic_prefix}servo_tendon_tension'
        ).id

        self._tendon_joint_id = self._model.joint(
            f'{self._topic_prefix}tendon_slide'
        ).id

        self._tendon_actuator_limits = (
            self._model.actuator_ctrlrange[self._servo_tendon_actuator_id]
        )

        self._tendon_actuator_limit_low = self._tendon_actuator_limits[0]

        self._tendon_actuator_limit_high = self._tendon_actuator_limits[1]

        self._tendon_actuator_limit_half_range = 0.5 * (
            self._tendon_actuator_limit_high - self._tendon_actuator_limit_low
        )

        self._tendon_joint_qpos_adr = self._model.jnt_qposadr[
            self._tendon_joint_id
        ]

        # Create the legs and leg descriptions
        self._leg_descriptions = self._spiderbot_description.leg_descriptions
        self._leg_names = [
            leg_description.leg_name
            for leg_description in self._leg_descriptions
        ]
        self._segment_lengths_per_leg = {}
        for i, leg_name in enumerate(self._leg_names):
            self._segment_lengths_per_leg[leg_name] = (
                self._leg_descriptions[i].segment_lengths
            )
        self._legs = {}
        for leg_name in self._leg_names:
            self._legs[leg_name] = SpiderLeg(
                leg_name,
                self._segment_lengths_per_leg[leg_name],
                self._model,
                self._data,
                self._topic_prefix
            )

        self._target_visible = False
        self._target_position = None
        self._target_quaternion = None
        self._target = self._data.body(f'{self._topic_prefix}target')
        self._target_z = self._model.body(f'{self._topic_prefix}target').pos[2]
        target_body_id = self._model.body(f'{self._topic_prefix}target').id
        self._target_mocap_id = self._model.body_mocapid[
            target_body_id
        ]
        self._target_geom_id = self._model.geom(
            f'{self._topic_prefix}target_geom'
        ).id

        self._pose_arrow_position = None
        self._pose_arrow_quaternion = None
        self._pose_arrow = self._data.body(f'{self._topic_prefix}pose_arrow')
        self._pose_arrow_z = self._model.body(
            f'{self._topic_prefix}pose_arrow'
        ).pos[2]
        pose_arrow_body_id = self._model.body(
            f'{self._topic_prefix}pose_arrow'
        ).id
        self._pose_arrow_mocap_id = self._model.body_mocapid[
            pose_arrow_body_id
        ]
        self._pose_arrow_geom_id = self._model.geom(
            f'{self._topic_prefix}pose_arrow_geom'
        ).id

        max_forceranges = self._model.actuator_forcerange[:, 1]
        self._max_total_torque = np.sum(max_forceranges)

    def reset(self) -> None:
        """Reset the Spiderbot to its starting state."""
        mujoco.mj_resetData(self._model, self._data)
        # Move the target back to where it should be if necessary
        if self._target_visible:
            self._data.mocap_pos[self._target_mocap_id] = (
                self._target_position
            )
            self._data.mocap_quat[self._target_mocap_id] = (
                self._target_quaternion
            )
        mujoco.mj_forward(self._model, self._data)
        for leg_name in self._leg_names:
            self._legs[leg_name].reset_leg()

    def get_model(self) -> MjModel:
        """Return the MuJoCo model."""
        return self._model

    def get_data(self) -> MjData:
        """Return the MuJoCo data."""
        return self._data

    def scale_action_to_range(
            self,
            action: float,
            range_low: float,
            half_range: float
            ) -> float:
        """Scale up an action in the range [-1, 1] to its full range."""
        return (range_low + ((action + 1.0) * half_range))

    def scale_position_to_action(
            self,
            position: float,
            range_low: float,
            half_range: float
            ) -> float:
        """Scale down a position in its full range to the range [-1, 1]."""
        return ((position - (range_low + half_range)) / half_range)

    def set_leg_targets(
            self,
            leg_targets: LegTargets
            ) -> None:
        """Move the mocaps to the targets."""
        leg_target_values = leg_targets.leg_targets
        if len(leg_target_values) != len(self._leg_names):
            return  # Break early
        leg_targets = dict(zip(self._leg_names, leg_target_values))
        for leg_name in self._leg_names:
            # Move the mocap to the target point
            self._legs[leg_name].set_mocap_target_visible(True)
            self._legs[leg_name].set_mocap_target(
                convert_vector3_to_list(leg_targets[leg_name])
            )

    def set_target_pose(
            self,
            spiderbot_target_pose: SpiderbotTargetPose
            ) -> None:
        """Set the target pose."""
        leg_poses_values = spiderbot_target_pose.leg_poses
        if len(leg_poses_values) != len(self._leg_names):
            return  # Break early
        tendon_slide_position = self.scale_action_to_range(
            spiderbot_target_pose.tendon_slide_action,
            self._tendon_actuator_limit_low,
            self._tendon_actuator_limit_half_range
        )
        self._data.ctrl[self._servo_tendon_actuator_id] = (
            tendon_slide_position
        )
        leg_poses = dict(zip(self._leg_names, leg_poses_values))
        if spiderbot_target_pose.actions_normalized:
            for leg_name in self._leg_names:
                leg_pose = leg_poses[leg_name]
                self._legs[leg_name].set_leg_actions(
                    leg_pose.coxa_qpos,
                    leg_pose.femur_qpos,
                    leg_pose.tibia_qpos,
                    leg_pose.tarsus_qpos
                )
        else:
            for leg_name in self._leg_names:
                leg_pose = leg_poses[leg_name]
                self._legs[leg_name].set_leg_target_angles(
                    leg_pose.coxa_qpos,
                    leg_pose.femur_qpos,
                    leg_pose.tibia_qpos,
                    leg_pose.tarsus_qpos
                )

    def set_target(
            self,
            locomotion_target: LocomotionTarget
            ) -> None:
        """Set the target for locomotion."""
        self._target_visible = True
        alpha = 1.0  # 0.75
        self._target_position = [
            locomotion_target.target_x,
            locomotion_target.target_y,
            self._target_z
        ]
        half_theta = locomotion_target.target_theta / 2.0
        self._target_quaternion = [
            np.cos(half_theta), 0.0, 0.0, np.sin(half_theta)
        ]
        self._model.geom_rgba[self._target_geom_id, 3] = alpha
        self._model.geom_rgba[self._pose_arrow_geom_id, 3] = alpha
        self._data.mocap_pos[self._target_mocap_id] = (
                    self._target_position
                )
        self._data.mocap_quat[self._target_mocap_id] = (
            self._target_quaternion
        )

    def _get_tendon_position(self) -> None:
        """Get the tendon position."""
        return self._data.qpos[self._tendon_joint_qpos_adr]

    def _get_tendon_action(self) -> float:
        """Get the tendon position."""
        return self.scale_position_to_action(
            self._get_tendon_position(),
            self._tendon_actuator_limit_low,
            self._tendon_actuator_limit_half_range
        )

    def _get_torque(self) -> float:
        """Get the torque of the actuators."""
        total_torque = 0.0
        for leg_name in self._leg_names:
            total_torque += self._legs[leg_name].get_torque()
        return total_torque

    def _get_normalized_torque(self) -> float:
        """Get the normalized torque of all the actuators."""
        return (self._get_torque() / self._max_total_torque)

    def create_pose_message(
            self,
            last_timestamp: float
            ) -> SpiderbotPose:
        """Get the pose as a message."""
        spiderbot_pose = construct_spiderbot_pose(
            last_timestamp,
            self._body,
            self._get_tendon_action(),
            self._leg_names,
            self._legs,
            self._get_normalized_torque()
        )
        return spiderbot_pose

    def _update_pose_arrow(self) -> None:
        """Move the pose arrows to match the pose."""
        self._pose_arrow_position = [
            self._body.xpos[0],
            self._body.xpos[1],
            self._pose_arrow_z
        ]
        self._data.mocap_pos[self._pose_arrow_mocap_id] = (
            self._pose_arrow_position
        )

        qx = self._body.xquat[1]
        qy = self._body.xquat[2]
        qz = self._body.xquat[3]
        qw = self._body.xquat[0]
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        half_yaw = yaw * 0.5
        yaw_quaternion = np.array([
            np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)
        ])
        self._pose_arrow_quaternion = yaw_quaternion
        self._data.mocap_quat[self._pose_arrow_mocap_id] = (
            self._pose_arrow_quaternion
        )

    def step(self) -> None:
        """Step the simulation."""
        mujoco.mj_step(self._model, self._data)
        self._update_pose_arrow()
