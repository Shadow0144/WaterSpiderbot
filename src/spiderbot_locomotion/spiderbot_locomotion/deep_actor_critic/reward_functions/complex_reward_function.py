"""Calculates the reward for a single step of RL based on several factors."""

import math

from rclpy.impl.rcutils_logger import RcutilsLogger

from spiderbot_interfaces.msg import SpiderbotPose

from .training_status import TrainingStatus


class ComplexRewardFunction():
    """Convenience class to calculate the reward for a single step of RL."""

    def __init__(
            self,
            logger: RcutilsLogger | None
            ):
        """Initialize the reward calculator."""
        self._logger = logger

        # Previous reward function state variables
        self._previous_x = None
        self._previous_y = None
        self._previous_distance = None
        self._previous_angular_distance = None
        self._time_s = 0.0
        self._target_reached = False
        self._episode_terminated = False

        # Convergence parameters
        self._distance_convergence = 0.05
        self._angle_convergence = 0.05

        # Hyperparameters for ranges
        self._target_speed = 0.02
        self._nominal_z = 0.4
        self._nominal_z_range = 0.2
        self._foot_off_ground_z = 0.05
        self._foot_max_z_above_body = 0.1
        self._min_qvel = 0.02
        self._max_qvel = 2.0

        # Hyperparameters for penalty strengths
        self._stationary_penalty = -100.0
        self._position_progress_reward = 1_000.0
        self._angle_progress_reward = 1_000.0
        self._tilt_penalty = -1.0
        self._height_penalty = -0.5
        self._angle_speed_penalty = -0.01
        self._feet_raised_penalty = -0.01
        self._feet_too_high_penalty = -0.02
        self._terminated_early_penalty = -10_000.0
        self._arrival_reward = 30.0
        self._reward_component_labels = [
            'Progress',
            'Facing',
            'Movement',
            'Tilt',
            'Height',
            'Angle Speed',
            'Feet Planted',
            'Feet Too High',
        ]

        # Terminate early conditions
        self._max_tilt = 0.8
        self._min_height = 0.1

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
        self.previous_angular_distance = None
        self.time_s = 0.0
        self.target = None
        self.target_reached = False
        self.episode_terminated = False

    def compute_step_reward(
            self,
            training_status: TrainingStatus,
            spiderbot_pose: SpiderbotPose,
            delta_time: float
            ) -> None:
        """Calculate per-step reward."""
        if (
            self._target is None or
            self._target_reached or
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
        self._time_s += delta_time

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
        max_z = self._nominal_z + self._nominal_z_range
        if position.z < min_z:
            z_distance = min_z - position.z
        elif position.z > max_z:
            z_distance = position.z - max_z
        else:
            z_distance = 0.0

        actuator_speeds = {}
        for leg_pose in spiderbot_pose.leg_poses:
            actuator_speeds[leg_pose.leg_name] = [
                leg_pose.coxa_qvel,
                leg_pose.femur_qvel,
                leg_pose.tibia_qvel
            ]

        current_distance = math.hypot(
            self._target[0] - position.x,
            self._target[1] - position.y
        )
        if self._previous_distance is None:
            self._previous_distance = current_distance

        current_angular_distance = abs(math.atan2(
            math.sin(yaw - target_theta),
            math.cos(yaw - target_theta)
        ))
        if self._previous_angular_distance is None:
            self._previous_angular_distance = current_angular_distance

        if self._previous_x is None:
            self._previous_x = position.x
        if self._previous_y is None:
            self._previous_y = position.y
        distance_traveled = math.hypot(
            self._previous_x - position.x,
            self._previous_y - position.y
        )
        if delta_time > 0.0:
            speed = distance_traveled / delta_time
        else:
            speed = 0.0
        target_speed_difference = (
            max(0.0, self._target_speed - speed)
        )

        legs_off_ground = 0
        actuators_not_actuating = 0
        legs_above_body = 0
        for leg_pose in spiderbot_pose.leg_poses:
            leg_actuator_speeds = actuator_speeds[leg_pose.leg_name]
            for actuator_speed in leg_actuator_speeds:
                if abs(actuator_speed) < self._min_qvel:
                    actuators_not_actuating += 1

            legs_off_ground += (
                1 if leg_pose.claw_z > self._foot_off_ground_z else 0
            )

            legs_above_body += (
                1 if leg_pose.claw_z > (
                    position.z + self._foot_max_z_above_body
                ) else 0
            )
        too_many_legs_off_ground = max(0, legs_off_ground - 4)

        reward_progress = (
            self._position_progress_reward *
            (self._previous_distance - current_distance)
        )
        self._previous_distance = current_distance

        reward_facing = (
                self._angle_progress_reward *
                (self._previous_angular_distance - current_angular_distance)
        )
        self._previous_angular_distance = current_angular_distance

        reward_movement = (
                self._stationary_penalty *
                target_speed_difference
        )
        self._previous_x = position.x
        self._previous_y = position.y

        reward_tilt = (
            self._tilt_penalty * tilt
        )

        reward_height = (
            self._height_penalty * z_distance
        )

        reward_angle_speed = (
            self._angle_speed_penalty * actuators_not_actuating
        )

        reward_feet_planted = (
            self._feet_raised_penalty * too_many_legs_off_ground
        )

        reward_feet_too_high = (
            self._feet_too_high_penalty * legs_above_body
        )

        total_reward = (
            reward_progress +
            reward_facing +
            reward_movement +
            reward_tilt +
            reward_height +
            reward_angle_speed +
            reward_feet_planted +
            reward_feet_too_high
        )

        self._episode_terminated = False
        if (
            abs(roll) > self._max_tilt or
            abs(pitch) > self._max_tilt or
            position.z < self._min_height
        ):
            total_reward += self._terminated_early_penalty
            self._episode_terminated = True

        if (
            current_distance < self._distance_convergence and
            current_angular_distance < self._angle_convergence
        ):
            total_reward += self._arrival_reward
            self._target_reached = True

        reward_component_values = [
            reward_progress,
            reward_facing,
            reward_movement,
            reward_tilt,
            reward_height,
            reward_angle_speed,
            reward_feet_planted,
            reward_feet_too_high,
        ]

        training_status.step_reward = total_reward
        training_status.target_reached = self._target_reached
        training_status.episode_terminated = self._episode_terminated
        training_status.reward_component_labels = self._reward_component_labels
        training_status.reward_component_values = reward_component_values
