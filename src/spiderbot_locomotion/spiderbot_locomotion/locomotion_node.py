"""Spiderbot locomotion node using a deep learning actor-critic."""

from functools import partial

import rclpy
from rclpy.node import Node

from spiderbot_interfaces.msg import LegTargets
from spiderbot_interfaces.msg import LocomotionTarget
from spiderbot_interfaces.msg import SpiderbotPose
from spiderbot_interfaces.msg import SpiderbotTargetPose
from spiderbot_interfaces.msg import TrainingStatus
from spiderbot_interfaces.srv import GetSpiderbotDescription
from spiderbot_interfaces.srv import GetTrainingConfiguration

from std_srvs.srv import Trigger

from .locomotion_module import LocomotionModule


class LocomotionNode(Node):
    """Spiderbot locomotion using a deep learning actor-critic."""

    def __init__(self) -> None:
        """Initialize and run a Spiderbot locomotor."""
        super().__init__('locomotion_node')

        self.get_logger().info(
            'Starting spiderbot locomotion node'
        )

        self.declare_parameter('force_use_pretrained_weights', False)
        self._force_use_pretrained_weights = self.get_parameter(
            'force_use_pretrained_weights'
        ).get_parameter_value().bool_value

        self._locomotion_module = None
        self._training_mode_enabled = False
        self._num_targets_per_episode = 0
        self._num_episodes_per_candidate = 0
        self._num_candidates_per_generation = 0

        self._spiderbot_description_client = self.create_client(
            GetSpiderbotDescription,
            'get_spiderbot_description'
        )
        while not self._spiderbot_description_client.wait_for_service(
            timeout_sec=1.0
        ):
            self.get_logger().info(
                'Waiting on get_spec_xml service',
                once=True
            )
        self._get_spiderbot_description()
        self.get_logger().info('Spiderbot description received')

        self._get_training_configuration_client = self.create_client(
            GetTrainingConfiguration,
            'get_training_configuration'
        )
        while not self._get_training_configuration_client.wait_for_service(
            timeout_sec=1.0
        ):
            self.get_logger().info(
                'Waiting on get_training_configuration service',
                once=True
            )
        self.get_logger().info('Spiderbot training configuration received')
        self._get_training_configuration()

        self._create_spiderbot_topics()

        self._start_training_episode_service = self.create_service(
            Trigger,
            'start_training_episode',
            self._start_training_episode_callback
        )

        self._start_training_client = self.create_client(
            Trigger,
            'start_training'
        )

        # Set the module after getting the description
        self._locomotion_module = LocomotionModule(
            self,
            self._spiderbot_description,
            self._training_mode_enabled,
            self._force_use_pretrained_weights,
            self._num_episodes_per_candidate,
            self._candidate_topic_prefixes,
            self._train_parallel
        )

        self._training_status_publishers = {}
        if self._train_parallel:
            self._topic_prefixes = self._candidate_topic_prefixes
        else:
            self._topic_prefixes = ['']
        for topic_prefix in self._topic_prefixes:
            self._training_status_publishers[topic_prefix] = (
                self.create_publisher(
                    TrainingStatus,
                    f'{topic_prefix}training_status',
                    10
                )
            )

        self._reset_learned_weights_service = self.create_service(
            Trigger,
            'reset_learned_weights',
            self._reset_learned_weights_callback
        )

        if self._training_mode_enabled:
            start_training_request = Trigger.Request()
            self._start_training_client.call_async(start_training_request)

        self.get_logger().info('Spiderbot locomotion node started')

    def is_running(self) -> bool:
        """Return if the node is running or if it's ready to shut down."""
        return True

    def _get_spiderbot_description(self) -> None:
        """Get the spec xml from the description."""
        request = GetSpiderbotDescription.Request()
        future = self._spiderbot_description_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        result = future.result()
        self._spiderbot_description = result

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
        self._num_candidates_per_generation = (
            len(self._candidate_topic_prefixes)
        )
        self._train_parallel = result.train_parallel
        # If training in parallel, each policy has its own nested namespace
        # If training in series, there is only the top-level namespace
        if self._train_parallel:
            self._topic_prefixes = result.candidate_topic_prefixes
        else:
            self._topic_prefixes = ['']

    def _create_spiderbot_topics(self) -> None:
        """Create all the topics unique to each spiderbot."""
        self._spiderbot_target_pose_publishers = {}
        self._leg_set_targets_publishers = {}
        self._spiderbot_pose_subscriptions = {}
        self._target_subscriptions = {}
        for topic_prefix in self._topic_prefixes:
            self._spiderbot_target_pose_publishers[topic_prefix] = (
                self.create_publisher(
                    SpiderbotTargetPose,
                    f'{topic_prefix}spiderbot_target_pose',
                    10
                )
            )

            self._leg_set_targets_publishers[topic_prefix] = (
                self.create_publisher(
                    LegTargets,
                    f'{topic_prefix}set_leg_targets',
                    10
                )
            )

            spiderbot_pose_callback_full = (
                partial(self._spiderbot_pose_callback, topic_prefix)
            )
            self._spiderbot_pose_subscriptions[topic_prefix] = (
                self.create_subscription(
                    SpiderbotPose,
                    f'{topic_prefix}spiderbot_pose',
                    spiderbot_pose_callback_full,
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

    def _start_training_episode_callback(
            self,
            _: Trigger.Request,
            response: Trigger.Response
            ) -> Trigger.Response:
        """Start a new training episode."""
        self._locomotion_module.start_training_episode()
        response.success = True
        return response

    def _spiderbot_pose_callback(
            self,
            topic_prefix: str,
            message: SpiderbotPose
            ) -> None:
        """Publish a set of leg targets whenever a new pose is received."""
        if self._locomotion_module is not None:
            self._locomotion_module.update(topic_prefix, message)

    def _locomotion_target_callback(
            self,
            topic_prefix: str,
            message: LocomotionTarget
            ) -> None:
        """Reset the simuation and has the Spiderbot move to the target."""
        if self._locomotion_module is not None:
            self._locomotion_module.set_target(topic_prefix, message)

    def _reset_learned_weights_callback(
            self,
            _: Trigger.Request,
            response: Trigger.Response
            ) -> Trigger.Response:
        """Backup the current weights and start with new random weights."""
        self._locomotion_module.reset_learned_weights()
        response.success = True
        response.message = 'Success'
        return response

    def publish_target_pose(
            self,
            topic_prefix: str,
            message: SpiderbotTargetPose
            ) -> None:
        """Publish target angles for the leg actuators."""
        self._spiderbot_target_pose_publishers[topic_prefix].publish(message)

    def publish_training_status(
            self,
            topic_prefix: str,
            training_status: TrainingStatus
            ) -> None:
        """Publish information on the training and the reward."""
        msg = TrainingStatus()
        msg.step_reward = training_status.step_reward
        msg.episode_reward = training_status.episode_reward
        msg.candidate_reward = training_status.candidate_reward
        msg.using_population_training = (
            training_status.using_population_training
        )
        msg.episode_number = training_status.episode_number
        msg.episodes_per_candidate = training_status.episodes_per_candidate
        msg.candidate_number = training_status.candidate_number
        msg.candidates_per_generation = (
            training_status.candidates_per_generation
        )
        msg.generation_number = training_status.generation_number
        msg.target_reached = training_status.target_reached
        msg.episode_terminated = training_status.episode_terminated
        msg.reward_component_labels = (
            training_status.reward_component_labels
        )
        msg.reward_component_values = (
            training_status.reward_component_values
        )
        self._training_status_publishers[topic_prefix].publish(msg)
