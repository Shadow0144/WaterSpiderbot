"""Calculates the reward for a single step of RL based on a canonical pose."""

import math

from rclpy.impl.rcutils_logger import RcutilsLogger

from spiderbot_interfaces.msg import SpiderbotPose

from .training_status import TrainingStatus


class CanonicalPoseRewardFunction():
    """Convenience class to calculate the reward for a single step of RL."""

    def __init__(
            self,
            logger: RcutilsLogger | None
            ) -> None:
        """Initialize the reward calculator."""
        self._logger = logger

        # Previous reward function state variables
        self._previous_x = None
        self._previous_y = None
        self._previous_distance = None
        self._previous_angular_distance = None
        self._target_reached = False
        self._episode_terminated = False

        # Convergence parameters
        self._distance_convergence = 0.1
        self._angle_convergence = 0.05

        # Hyperparameters for ranges
        self._target_speed = 0.02
        self._nominal_z = 0.35
        self._nominal_z_range = 0.1

        # Hyperparameters for penalty strengths
        self._position_progress_reward = 1_000.0
        self._angle_progress_reward = 10.0
        self._tilt_penalty = -10.0
        self._height_penalty = -10.0
        self._coxa_divergence_strength = 0.1
        self._femur_divergence_strength = 1.0
        self._tibia_divergence_strength = 1.0
        self._tarsus_divergence_strength = 1.0
        self._pose_divergence_penalty = -0.001
        self._torque_penalty = -10.0
        self._arrival_reward = 100.0
        self._terminated_early_penalty = -10_000.0
        self._reward_component_labels = [
            'Progress',
            'Facing',
            'Tilt',
            'Height',
            'Pose',
            'Torque',
            'Arrival',
        ]

        # Terminate early conditions
        self._max_tilt = 1.0
        self._min_height = 0.0

    def set_target(
            self,
            target: list[float]
            ) -> None:
        """Set the training target."""
        self._target = target
        self._target_reached = False

    def start_new_training_episode(self) -> None:
        """Reset the internal state variables for the episode."""
        self._previous_x = None
        self._previous_y = None
        self._previous_distance = None
        self._previous_angular_distance = None
        self._target = None
        self._target_reached = False
        self._episode_terminated = False

    def compute_step_reward(
            self,
            training_status: TrainingStatus,
            spiderbot_pose: SpiderbotPose,
            delta_time: float
            ) -> None:
        """Calculate per-step reward."""
        if (
            self._target is None or
            self._episode_terminated
        ):
            reward_component_values = (
                [0.0] * len(self._reward_component_labels)
            )
            training_status.step_reward = 0.0
            training_status.target_reached = self._target_reached
            training_status.episode_terminated = self._episode_terminated
            training_status.reward_component_labels = (
                self._reward_component_labels
            )
            training_status.reward_component_values = (
                reward_component_values
            )
            return  # Return early

        position = spiderbot_pose.body_odometry.pose.pose.position
        orientation = spiderbot_pose.body_odometry.pose.pose.orientation

        qx = orientation.x
        qy = orientation.y
        qz = orientation.z
        qw = orientation.w
        roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx**2 + qy**2))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        target_theta = self._target[2]

        tilt = (roll**2 + pitch**2)

        min_z = self._nominal_z - self._nominal_z_range
        # No max z
        if position.z < min_z:
            z_distance = min_z - position.z
        else:
            z_distance = 0.0

        current_distance = math.hypot(self._target[0] - position.x,
                                      self._target[1] - position.y)
        if self._previous_distance is None:
            self._previous_distance = current_distance

        current_angular_distance = abs(math.atan2(
            math.sin(yaw - target_theta),
            math.cos(yaw - target_theta)
        ))
        if self._previous_angular_distance is None:
            self._previous_angular_distance = current_angular_distance

        reward_progress = (
            self._position_progress_reward *
            (self._previous_distance - current_distance)
        )
        self._previous_x = position.x
        self._previous_y = position.y
        self._previous_distance = current_distance

        reward_facing = (
                self._angle_progress_reward *
                (self._previous_angular_distance - current_angular_distance)
        )
        self._previous_angular_distance = current_angular_distance

        reward_tilt = (
            self._tilt_penalty * tilt
        )

        reward_height = (
            self._height_penalty * z_distance
        )

        qpose_divergence = 0.0
        for leg_pose in spiderbot_pose.leg_poses:
            qpose_divergence += (
                (self._coxa_divergence_strength * abs(leg_pose.coxa_qpos)) +
                (self._femur_divergence_strength * abs(leg_pose.femur_qpos)) +
                (self._tibia_divergence_strength * abs(leg_pose.tibia_qpos)) +
                (self._tarsus_divergence_strength * abs(leg_pose.tarsus_qpos))
            )
        qpose_divergence *= qpose_divergence  # Square it
        reward_pose = qpose_divergence * self._pose_divergence_penalty

        reward_torque = spiderbot_pose.normalized_torque * self._torque_penalty

        reward_arrival = 0.0
        self._target_reached = False
        if (
            current_distance < self._distance_convergence and
            current_angular_distance < self._angle_convergence
        ):
            reward_arrival = self._arrival_reward
            self._target_reached = True

        reward_terminated = 0.0
        self._episode_terminated = False
        if (
            abs(roll) > self._max_tilt or
            abs(pitch) > self._max_tilt or
            position.z < self._min_height
        ):
            reward_terminated = self._terminated_early_penalty
            self._episode_terminated = True

        total_reward = (
            reward_progress +
            reward_facing +
            reward_tilt +
            reward_height +
            reward_arrival +
            reward_pose +
            reward_torque +
            reward_terminated
        )

        reward_component_values = [
            reward_progress,
            reward_facing,
            reward_tilt,
            reward_height,
            reward_pose,
            reward_torque,
            reward_arrival,
        ]

        training_status.step_reward = total_reward
        training_status.target_reached = self._target_reached
        training_status.episode_terminated = self._episode_terminated
        training_status.reward_component_labels = self._reward_component_labels
        training_status.reward_component_values = reward_component_values
