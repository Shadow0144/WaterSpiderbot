"""Generate training targets."""

import math
import random
from functools import partial

from rclpy.node import Node
from rclpy.task import Future

from spiderbot_interfaces.msg import LocomotionTarget
from spiderbot_interfaces.msg import SpiderbotPose
from spiderbot_interfaces.msg import TrainingStatus
from spiderbot_interfaces.srv import GetTrainingConfiguration

from std_msgs.msg import Int32

from std_srvs.srv import Trigger


class TargetGeneratorNode(Node):
    """A node for generating training targets for a Spiderbot."""

    def __init__(self) -> None:
        """Initialize and run a brain."""
        super().__init__('target_generator_node')

        self.get_logger().info(
            'Starting spiderbot training target generator node'
        )

        self.declare_parameter('stationary_target', True)
        self._stationary_target = self.get_parameter(
            'stationary_target'
        ).get_parameter_value().bool_value

        self.declare_parameter('relative_target', False)
        self._relative_target = self.get_parameter(
            'relative_target'
        ).get_parameter_value().bool_value

        self._last_timestamp = -1

        self._training_started = False

        # Training parameters
        self._time_to_reach_target_s = 10.0
        self._num_targets_per_episodes = 30
        self._num_episodes_per_candidate = 10
        self._num_candidates_per_generation = 3
        self._train_parallel = True

        self._candidate_topic_prefixes = []
        for c in range(self._num_candidates_per_generation):
            self._candidate_topic_prefixes.append(f'candidate{c + 1}/')
        self._topic_prefixes = (
            self._candidate_topic_prefixes
            if self._train_parallel else
            ['']
        )

        # Locomotion target parameters
        if self._stationary_target:
            self._distance_scaling = 0.0
            self._rotation_half_range = 0.0
            self._direction_jitter_half_range = 0.0
            self._rotation_jitter_half_range = 0.0
        else:
            self._distance_scaling = 0.10
            self._rotation_half_range = math.pi / 16.0
            self._direction_jitter_half_range = math.pi / 16.0
            self._rotation_jitter_half_range = math.pi / 32.0
        self._create_new_target_on_reaching = (
            not self._train_parallel and False
        )

        self._targets = {}
        for topic_prefix in self._topic_prefixes:
            self._targets[topic_prefix] = [0.0, 0.0, 0.0]

        self._waiting_for_simulation_reply = True
        self._waiting_for_locomotion_reply = True
        self._time_left_to_reach_target_s = 0.0
        self._num_targets_remaining = 0

        self._episode_terminated = {}
        self._spiderbot_body_xs = {}
        self._spiderbot_body_ys = {}
        self._spiderbot_yaws = {}
        self._episode_directions = {}
        self._episode_rotations = {}
        self._new_episode = True
        for topic_prefix in self._topic_prefixes:
            self._episode_terminated[topic_prefix] = False
            self._spiderbot_body_xs[topic_prefix] = 0.0
            self._spiderbot_body_ys[topic_prefix] = 0.0
            self._spiderbot_yaws[topic_prefix] = 0.0
            self._episode_directions[topic_prefix] = 0.0
            self._episode_rotations[topic_prefix] = 0.0

        self._create_spiderbot_topics()

        self._get_training_configuration_service = self.create_service(
            GetTrainingConfiguration,
            'get_training_configuration',
            self._get_training_configuration_callback
        )

        self._start_training_service = self.create_service(
            Trigger,
            'start_training',
            self._start_training_callback
        )

        self._start_training_episode_client = self.create_client(
            Trigger,
            'start_training_episode'
        )

        self._reset_simulation_client = self.create_client(
            Trigger,
            'reset_simulation'
        )
        while not self._reset_simulation_client.wait_for_service(
            timeout_sec=1.0
        ):
            self.get_logger().info(
                'Waiting on reset simulation service',
                once=True
            )
        self.get_logger().info('Simulation connected')

        self.get_logger().info('Spiderbot target generator node started')

    def is_running(self) -> bool:
        """Return if the node is running."""
        return True

    def _create_spiderbot_topics(self) -> None:
        """Create the topics for each spiderbot."""
        self._target_publishers = {}
        self._target_number_publishers = {}
        self._spiderbot_pose_subscriptions = {}
        self._training_status_subscriptions = {}
        for topic_prefix in self._topic_prefixes:
            self._target_publishers[topic_prefix] = (
                self.create_publisher(
                    LocomotionTarget,
                    f'{topic_prefix}locomotion_target',
                    10
                )
            )

            self._target_number_publishers[topic_prefix] = (
                self.create_publisher(
                    Int32,
                    f'{topic_prefix}locomotion_target_number',
                    10
                )
            )

            spiderbot_pose_callback_full = (
                partial(self._spiderbot_pose_callback, topic_prefix)
            )
            self._spiderbot_pose_subscription = (
                self.create_subscription(
                    SpiderbotPose,
                    f'{topic_prefix}spiderbot_pose',
                    spiderbot_pose_callback_full,
                    10
                )
            )

            training_status_callback_full = (
                partial(self._training_status_callback, topic_prefix)
            )
            self._training_status_subscriptions[topic_prefix] = (
                self.create_subscription(
                    TrainingStatus,
                    f'{topic_prefix}training_status',
                    training_status_callback_full,
                    10
                )
            )

    def _spiderbot_pose_callback(
            self,
            topic_prefix: str,
            message: SpiderbotPose
            ) -> None:
        """Handle the updated Spiderbot pose."""
        # Update the stored position of the Spiderbot
        pose = message.body_odometry.pose.pose
        # Position
        self._spiderbot_body_xs[topic_prefix] = pose.position.x
        self._spiderbot_body_ys[topic_prefix] = pose.position.y
        # Angle
        qx = pose.orientation.x
        qy = pose.orientation.y
        qz = pose.orientation.z
        qw = pose.orientation.w
        self._spiderbot_yaws[topic_prefix] = (
            math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        )

        # Return early if the training has not started
        #  (i.e. the locomotion node has not requested a start yet)
        # or the simulation or locomotion nodes have been
        # requested to start a new episode but have not finished
        if (
            not self._training_started or
            self._waiting_for_simulation_reply or
            self._waiting_for_locomotion_reply
        ):
            return

        # Get the time between the last poses and
        # decide to update the training target if too much time has passed
        delta_time = self._get_delta_time_from_timestamp(message)
        self._time_left_to_reach_target_s -= delta_time
        if self._time_left_to_reach_target_s <= 0.0:
            self._generate_targets()

    def _training_status_callback(
            self,
            topic_prefix: str,
            message: TrainingStatus
            ) -> None:
        """Handle updates of the training status."""
        # If it's enabled and a Spiderbot has reached a target,
        # generate new ones
        if self._create_new_target_on_reaching and message.target_reached:
            self._generate_targets()
        # If we are training in series and the episode has terminated,
        # set the number of targets remaining to 0 to trigger a simulation
        # reset when generating the next target
        if message.episode_terminated:
            if self._train_parallel:
                self._episode_terminated[topic_prefix] = True
                if all(self._episode_terminated.values()):
                    self._start_new_episode()
            else:
                self._start_new_episode()

    def _start_new_episode(self) -> None:
        """Reset the simulation and locomotion nodes and start an episode."""
        self._new_episode = True
        self._waiting_for_simulation_reply = True
        self._waiting_for_locomotion_reply = True
        simulation_request = Trigger.Request()
        simulation_future = self._reset_simulation_client.call_async(
            simulation_request
        )
        simulation_future.add_done_callback(
            self._reset_simulation_callback
        )
        locomotion_request = Trigger.Request()
        locomotion_future = self._start_training_episode_client.call_async(
            locomotion_request
        )
        locomotion_future.add_done_callback(
            self._start_training_episode_callback
        )
        self._num_targets_remaining = self._num_targets_per_episodes
        for topic_prefix in self._topic_prefixes:
            self._episode_terminated[topic_prefix] = False

    def _generate_targets(self) -> None:
        """Create a training target near the Spiderbot and publish it."""
        if (
            self._waiting_for_simulation_reply or
            self._waiting_for_locomotion_reply
        ):
            # Continue to wait until both the simulation
            # and the locomotion nodes are ready
            return

        if self._num_targets_remaining <= 0:
            self._start_new_episode()
        else:
            self._num_targets_remaining -= 1

            for topic_prefix in self._topic_prefixes:
                if self._stationary_target:
                    self._targets[topic_prefix] = [
                        0.0,
                        0.0,
                        0.0
                    ]
                else:
                    if self._new_episode:
                        self._episode_directions[topic_prefix] = (
                            random.uniform(0.0, 2.0 ** math.pi)
                        )
                        self._episode_rotations[topic_prefix] = (
                            random.uniform(
                                -self._rotation_half_range,
                                +self._rotation_half_range
                            )
                        )

                    direction = (
                        self._episode_directions[topic_prefix] + (
                            random.uniform(
                                -self._direction_jitter_half_range,
                                self._direction_jitter_half_range
                            )
                        )
                    )
                    direction_x = math.cos(direction) * self._distance_scaling
                    direction_y = math.sin(direction) * self._distance_scaling
                    if self._relative_target:
                        target_x = (
                            self._spiderbot_body_xs[topic_prefix] + direction_x
                        )
                        target_y = (
                            self._spiderbot_body_ys[topic_prefix] + direction_y
                        )

                        rotation = (
                            self._episode_rotations[topic_prefix] +
                            random.uniform(
                                -self._rotation_jitter_half_range,
                                +self._rotation_jitter_half_range
                            )
                        )
                        target_angle = (
                            self._spiderbot_yaws[topic_prefix] + rotation
                        )
                    else:
                        target_x = (
                            self._targets[topic_prefix][0] + direction_x
                        )
                        target_y = (
                            self._targets[topic_prefix][1] + direction_y
                        )

                        rotation = (
                            self._episode_rotations[topic_prefix] +
                            random.uniform(
                                -self._rotation_jitter_half_range,
                                +self._rotation_jitter_half_range
                            )
                        )
                        target_angle = (
                            self._targets[topic_prefix][2] + rotation
                        )

                    self._targets[topic_prefix] = [
                        target_x,
                        target_y,
                        target_angle
                    ]

                self._set_target(
                    topic_prefix,
                    self._targets[topic_prefix]
                )

            self._new_episode = False
            self._time_left_to_reach_target_s = self._time_to_reach_target_s

    def _get_training_configuration_callback(
            self,
            _: GetTrainingConfiguration.Request,
            response: GetTrainingConfiguration.Response
            ) -> GetTrainingConfiguration.Response:
        """Provide the training configuration."""
        response.training_mode_enabled = True
        response.num_targets_per_episode = self._num_targets_per_episodes
        response.num_episodes_per_candidate = self._num_episodes_per_candidate
        response.candidate_topic_prefixes = self._candidate_topic_prefixes
        response.train_parallel = self._train_parallel
        return response

    def _start_training_callback(
            self,
            _: Trigger.Request,
            response: Trigger.Response
            ) -> Trigger.Response:
        """Enable the training when the locomotion node is up and ready."""
        self._training_started = True
        self._start_new_episode()
        response.success = True
        return response

    def _reset_simulation_callback(
            self,
            _: Future
            ) -> None:
        """Publish a new training target for the new episode."""
        self._waiting_for_simulation_reply = False
        self._generate_targets()

    def _start_training_episode_callback(
            self,
            _: Future
            ) -> None:
        """Publish a new training target for the new episode."""
        self._waiting_for_locomotion_reply = False
        self._generate_targets()

    def _set_target(
            self,
            topic_prefix: str,
            locomotion_target: LocomotionTarget
            ) -> None:
        """Publish a new training target."""
        target_message = LocomotionTarget()
        target_message.target_x = locomotion_target[0]
        target_message.target_y = locomotion_target[1]
        target_message.target_theta = locomotion_target[2]
        self._target_publishers[topic_prefix].publish(target_message)
        target_num = (
            self._num_targets_per_episodes - self._num_targets_remaining
        )
        target_number_message = Int32()
        target_number_message.data = target_num
        self._target_number_publishers[topic_prefix].publish(
            target_number_message
        )
        if topic_prefix:
            self.get_logger().info(
                f'[{topic_prefix}] '
                f'Setting training target '
                f'({target_num}/{self._num_targets_per_episodes}): '
                f'{[f"{item:.6f}" for item in locomotion_target]}'
            )
        else:
            self.get_logger().info(
                f'Setting training target '
                f'({target_num}/{self._num_targets_per_episodes}): '
                f'{[f"{item:.6f}" for item in locomotion_target]}'
            )

    def _get_delta_time_from_timestamp(
            self,
            spiderbot_pose_message: SpiderbotPose
            ) -> float:
        """Get the change in time between messages."""
        if self._last_timestamp < 0.0:
            # Skip the first update to make sure we have an
            # appropriate delta time
            self._last_timestamp = spiderbot_pose_message.timestamp
            return 0.0
        else:
            delta_time = (
                spiderbot_pose_message.timestamp - self._last_timestamp
            )
            self._last_timestamp = spiderbot_pose_message.timestamp
            return delta_time

    def update(self) -> None:
        """Update the node."""
        # The node updates via callbacks triggered by other nodes,
        # so there's nothing to do here
        pass
