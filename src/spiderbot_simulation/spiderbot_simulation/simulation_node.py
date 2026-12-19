"""Simulate a Spiderbot and launch an interactive viewer."""

import time
from functools import partial

import mujoco

import rclpy
from rclpy.node import Node

from spiderbot_interfaces.msg import LegTargets
from spiderbot_interfaces.msg import LocomotionTarget
from spiderbot_interfaces.msg import SpiderbotPose
from spiderbot_interfaces.msg import SpiderbotTargetPose
from spiderbot_interfaces.msg import TrainingStatus
from spiderbot_interfaces.srv import GetSpiderbotDescription
from spiderbot_interfaces.srv import GetTrainingConfiguration
from spiderbot_interfaces.srv import GetWorldDescription

from std_msgs.msg import Int32

from std_srvs.srv import Trigger

from .simulated_spiderbot import SimulatedSpiderbot
from .simulation_viewer import SimulationViewer


class SimulationNode(Node):
    """A simulation node for a Spiderbot."""

    def __init__(self) -> None:
        """Initialize and run a simulation."""
        super().__init__('simulation_node')

        self.get_logger().info('Starting spiderbot simulation node')

        self._last_timestamp = time.time()

        target_publish_rate_ps = 60.0
        self._publish_interval = 1.0 / target_publish_rate_ps
        self._last_publish_timestamp = self._last_timestamp

        self._simulation_timestamp_remainder = 0.0

        self._training_mode_enabled = False
        self._num_targets_per_episode = 0
        self._num_episodes_per_candidate = 0
        self._num_candidates_per_generation = 0

        self._simulated_spiderbots = {}
        self._candidate_topic_prefixes = []
        self._topic_prefixes = []

        self._reset_simulation_service = self.create_service(
            Trigger,
            'reset_simulation',
            self._reset_simulation_callback
        )

        self._get_training_configuration_client = self.create_client(
            GetTrainingConfiguration,
            'get_training_configuration'
        )
        while not self._get_training_configuration_client.wait_for_service(
            timeout_sec=1.0
        ):
            self.get_logger().info(
                'Waiting on training configuration service',
                once=True
            )
        self._get_training_configuration()
        self.get_logger().info('Spiderbot training configuration received')

        self._world_description_client = self.create_client(
            GetWorldDescription,
            'get_world_description')
        while not self._world_description_client.wait_for_service(
            timeout_sec=1.0
        ):
            self.get_logger().info(
                'Waiting on world description service',
                once=True)
        self._world_description = self._get_world_description()
        self.get_logger().info('World description received')

        self._spiderbot_description_client = self.create_client(
            GetSpiderbotDescription,
            'get_spiderbot_description')
        while not self._spiderbot_description_client.wait_for_service(
            timeout_sec=1.0
        ):
            self.get_logger().info(
                'Waiting on spiderbot description service',
                once=True)
        self._spiderbot_description = self._get_spiderbot_description()
        self.get_logger().info('Spiderbot description received')

        spec = mujoco.MjSpec.from_string(self._spiderbot_description.spec_xml)
        spec.compiler.meshdir = self._spiderbot_description.mesh_dir
        spec.compiler.texturedir = self._spiderbot_description.texture_dir
        model = spec.compile()
        self._simulation_timestep = model.opt.timestep
        if self._simulation_timestep <= 0.0:
            raise ValueError('Model timestep must be greater than zero')

        self._create_spiderbot_topics()

        for topic_prefix in self._topic_prefixes:
            self._simulated_spiderbots[topic_prefix] = SimulatedSpiderbot(
                topic_prefix,
                self._world_description,
                self._spiderbot_description
            )

        self._viewer = SimulationViewer(
            self.get_logger(),
            self._topic_prefixes,
            self._simulated_spiderbots,
            self._train_parallel
        )
        if self._training_mode_enabled:
            self._viewer.set_training_configuration(
                self._num_targets_per_episode,
                self._num_episodes_per_candidate,
                self._num_candidates_per_generation
            )

        self._last_timestamp = time.time()

        self.get_logger().info('Spiderbot simulation node started')

    def destroy_node(self) -> None:
        """Destroy the window and finish destroying the node."""
        self._viewer.destroy()
        super().destroy_node()

    def is_running(self) -> bool:
        """Return if the node is running or if it's ready to shut down."""
        return self._viewer.is_running()

    def _get_world_description(self) -> GetWorldDescription.Response:
        """Get the spec xml from the description."""
        request = GetWorldDescription.Request()
        future = self._world_description_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def _get_spiderbot_description(self) -> GetSpiderbotDescription.Response:
        """Get the spec xml from the description."""
        request = GetSpiderbotDescription.Request()
        future = self._spiderbot_description_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def _get_training_configuration(self) -> None:
        """Get the training configuration from the brain."""
        request = GetTrainingConfiguration.Request()
        future = self._get_training_configuration_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        result = future.result()
        self._training_mode_enabled = result.training_mode_enabled
        self._num_targets_per_episode = result.num_targets_per_episode
        self._num_episodes_per_candidate = result.num_episodes_per_candidate
        self._candidate_topic_prefixes = result.candidate_topic_prefixes
        self._train_parallel = result.train_parallel
        self._num_candidates_per_generation = (
            len(self._candidate_topic_prefixes)
        )
        self._topic_prefixes = (
            self._candidate_topic_prefixes
            if self._train_parallel else
            ['']
        )

    def _create_spiderbot_topics(self) -> None:
        """Create the topics for each spiderbot."""
        self._spiderbot_pose_publishers = {}
        self._leg_targets_subscriptions = {}
        self._spiderbot_target_pose_subscriptions = {}
        self._target_subscriptions = {}
        self._target_number_subscriptions = {}
        self._training_status_subscriptions = {}
        for topic_prefix in self._topic_prefixes:
            self._spiderbot_pose_publishers[topic_prefix] = (
                self.create_publisher(
                    SpiderbotPose,
                    f'{topic_prefix}spiderbot_pose',
                    10
                )
            )

            leg_targets_callback_full = (
                partial(self._leg_targets_callback, topic_prefix)
            )
            self._leg_targets_subscriptions[topic_prefix] = (
                self.create_subscription(
                    LegTargets,
                    f'{topic_prefix}leg_targets',
                    leg_targets_callback_full,
                    10
                )
            )

            spiderbot_target_pose_callback_full = (
                partial(self._spiderbot_target_pose_callback, topic_prefix)
            )
            self._spiderbot_target_pose_subscriptions[topic_prefix] = (
                self.create_subscription(
                    SpiderbotTargetPose,
                    f'{topic_prefix}spiderbot_target_pose',
                    spiderbot_target_pose_callback_full,
                    10
                )
            )

            locomotion_target_callback_full = (
                partial(self._locomotion_target_callback, topic_prefix)
            )
            self._target_subscriptions[topic_prefix] = (
                self.create_subscription(
                    LocomotionTarget,
                    f'{topic_prefix}locomotion_target',
                    locomotion_target_callback_full,
                    10
                )
            )

            target_number_callback_full = (
                partial(self._target_number_callback, topic_prefix)
            )
            self._target_number_subscriptions[topic_prefix] = (
                self.create_subscription(
                    Int32,
                    f'{topic_prefix}locomotion_target_number',
                    target_number_callback_full,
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

    def _leg_targets_callback(
            self,
            topic_prefix: str,
            message: LegTargets
            ) -> None:
        """Move the mocaps to the targets."""
        if topic_prefix in self._simulated_spiderbots.keys():
            self._simulated_spiderbots[topic_prefix].set_leg_targets(message)

    def _spiderbot_target_pose_callback(
            self,
            topic_prefix: str,
            message: SpiderbotTargetPose
            ) -> None:
        """Update the targets for the actuators."""
        if topic_prefix in self._simulated_spiderbots.keys():
            self._simulated_spiderbots[topic_prefix].set_target_pose(message)

    def _locomotion_target_callback(
            self,
            topic_prefix: str,
            message: LocomotionTarget
            ) -> None:
        """Move the target to the location and make it visible."""
        if topic_prefix in self._simulated_spiderbots.keys():
            self._simulated_spiderbots[topic_prefix].set_target(message)
            self._viewer.update_target(topic_prefix, message)

    def _target_number_callback(
            self,
            topic_prefix: str,
            message: Int32
            ) -> None:
        """Update the viewer with the current target number."""
        self._viewer.update_target_number(topic_prefix, message.data)

    def _training_status_callback(
            self,
            topic_prefix: str,
            message: TrainingStatus
            ) -> None:
        """Enable displaying and update the information on the training."""
        self._viewer.update_training_status(topic_prefix, message)

    def _reset_simulation_callback(
            self,
            _: Trigger.Request,
            response: Trigger.Response
            ) -> Trigger.Response:
        """Reset simulation."""
        for spiderbot in self._simulated_spiderbots.values():
            spiderbot.reset()
        self._publish_poses()
        response.success = True
        return response

    def _publish_poses(self) -> None:
        """Publish the current pose."""
        for topic_prefix in self._topic_prefixes:
            if (
                topic_prefix in self._simulated_spiderbots.keys() and
                topic_prefix in self._spiderbot_pose_publishers.keys()
            ):
                spiderbot = self._simulated_spiderbots[topic_prefix]
                spiderbot_pose_msg = spiderbot.create_pose_message(
                    self._last_timestamp
                )
                self._spiderbot_pose_publishers[topic_prefix].publish(
                    spiderbot_pose_msg
                )
                self._viewer.update_spiderbot_pose(
                    topic_prefix, spiderbot_pose_msg
                )

    def update(self) -> None:
        """Step the physics, publish the pose, and update the render."""
        if not self._viewer.is_running():
            return

        current_timestamp = time.time()
        time_elapsed = (
            current_timestamp -
            self._last_timestamp +
            self._simulation_timestamp_remainder
        )
        time_elapsed = min(time_elapsed, self._publish_interval)
        publish_time_elapsed = current_timestamp - self._last_publish_timestamp
        self._last_timestamp = current_timestamp

        # Step the physics
        num_simulation_steps = int(time_elapsed / self._simulation_timestep)
        self._simulation_timestamp_remainder = (
            time_elapsed % self._simulation_timestep
        )
        for _ in range(num_simulation_steps):
            for spiderbot in self._simulated_spiderbots.values():
                spiderbot.step()

        # Publish the current pose if enough time has elapsed
        if publish_time_elapsed >= self._publish_interval:
            self._publish_poses()
            self._last_publish_timestamp = current_timestamp

        # Update the renderer (It maintains its own internal interval)
        self._viewer.update(current_timestamp)
