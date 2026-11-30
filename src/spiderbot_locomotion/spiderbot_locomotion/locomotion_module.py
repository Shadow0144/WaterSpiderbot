"""A locomotion module using a Deep Neural Network."""

import time

import numpy as np

from rclpy.node import Node

from spiderbot_common import (
    construct_target_pose,
    convert_spiderbot_description_to_variables
)

from spiderbot_interfaces.msg import LocomotionTarget
from spiderbot_interfaces.msg import SpiderbotPose
from spiderbot_interfaces.srv import GetSpiderbotDescription

from .deep_actor_critic.parallel_policy_trainer import ParallelPolicyTrainer
from .deep_actor_critic.policy.deep_soft_actor_critics_policy import (
    DeepSoftActorCriticsPolicy
)
from .deep_actor_critic.reward_functions.training_status import TrainingStatus
from .deep_actor_critic.series_policy_trainer import SeriesPolicyTrainer


class LocomotionModule():
    """A locomotion module using a Deep Neural Network Actor-Critic policy."""

    def __init__(
            self,
            locomotion_node: Node,
            spiderbot_description: GetSpiderbotDescription.Response,
            training_mode_enabled: bool,
            force_use_pretrained_weights: bool,
            num_episodes_per_candidate: int,
            candidate_topic_prefixes: list[str],
            train_parallel: bool
            ) -> None:
        """Initialize the locomotion module."""
        self._locomotion_node = locomotion_node
        self._spiderbot_description = spiderbot_description
        (
            self._leg_descriptions,
            self._leg_names,
            self._segment_lengths_per_leg,
            self._spec,
            self._model,
            self._data,
            self._body,
            self._legs
        ) = convert_spiderbot_description_to_variables(
            self._spiderbot_description
        )

        self._logger = self._locomotion_node.get_logger()

        self._last_timestamp = -1.0

        self._target = None

        self._is_resetting = False

        self._training = training_mode_enabled
        self._force_use_pretrained_weights = force_use_pretrained_weights
        self._num_episodes_per_candidate = num_episodes_per_candidate
        self._candidate_topic_prefixes = candidate_topic_prefixes
        self._num_candidates_per_generation = len(
            self._candidate_topic_prefixes
        )
        self._train_parallel = self._training and train_parallel
        self._using_population_training = (
            self._training and self._num_episodes_per_candidate > 1
        )

        self._are_actions_normalized = True
        if self._training:
            if self._train_parallel:
                self._policy_trainer = (
                    ParallelPolicyTrainer(
                        self._logger,
                        self._candidate_topic_prefixes,
                        self._num_episodes_per_candidate
                    )
                )
            else:
                self._policy_trainer = (
                    SeriesPolicyTrainer(
                        self._logger,
                        self._candidate_topic_prefixes,
                        self._num_episodes_per_candidate
                    )
                )
            self._policy_trainer.load_population_checkpoint()
            self._are_actions_normalized = (
                    self._policy_trainer.get_are_actions_normalized()
            )
        else:
            self._policy = DeepSoftActorCriticsPolicy(
                self._logger,
                'model_weights.pt',
                self._force_use_pretrained_weights
            )
            self._policy.load_model_weights()
            self._are_actions_normalized = (
                self._policy.get_are_actions_normalized()
            )

    def set_training_mode_enabled(
            self,
            training_mode_enabled: bool
            ) -> None:
        """Toggle if training mode is enabled."""
        self._training_mode_enabled = training_mode_enabled

    def _update_delta_time(
            self,
            spiderbot_pose: SpiderbotPose
            ) -> None:
        """Get the change in time between messages."""
        timestamp = spiderbot_pose.timestamp
        if self._last_timestamp < 0.0:
            self._last_timestamp = timestamp
            self._delta_time = 0.0
        else:
            self._delta_time = timestamp - self._last_timestamp
            self._last_timestamp = timestamp

    def update(
            self,
            topic_prefix: str,
            spiderbot_pose: SpiderbotPose
            ) -> None:
        """Walk the spiderbot towards its target."""
        self._update_delta_time(spiderbot_pose)

        action_t = None
        if not self._training:
            action_t = self._policy.select_action(
                spiderbot_pose
            )
        else:
            action_t = self.train_step(
                topic_prefix,
                spiderbot_pose
            )

        if action_t is not None:
            self.publish_target_pose(
                topic_prefix,
                action_t
            )

    def train_step(
            self,
            topic_prefix: str,
            spiderbot_pose: SpiderbotPose
            ) -> np.ndarray | None:
        """Perform a single training step."""
        action_t, training_status = self._policy_trainer.train_step(
                topic_prefix,
                spiderbot_pose,
                self._delta_time
        )

        if not training_status:
            return None

        training_status.using_population_training = (
            self._using_population_training
        )

        self._locomotion_node.publish_training_status(
            topic_prefix,
            training_status
        )

        if training_status.target_reached:
            if topic_prefix:
                self._logger.info(
                    f'[{topic_prefix}] '
                    'Target reached',
                    throttle_duration_sec=1.0
                )
            else:
                self._logger.info(
                    'Target reached',
                    throttle_duration_sec=1.0
                )

        if training_status.episode_terminated:
            if topic_prefix:
                self._logger.info(
                    f'[{topic_prefix}] '
                    'Training episode terminated',
                    throttle_duration_sec=1.0
                )
            else:
                self._logger.info(
                    'Training episode terminated',
                    throttle_duration_sec=1.0
                )

        return action_t

    def publish_target_pose(
            self,
            topic_prefix: str,
            action_t: np.ndarray
            ) -> None:
        """Publish target action_t for the leg actuators."""
        if action_t is None:
            return
        tendon_slide_action = float(action_t[0])
        target_action_t_per_leg = {}
        num_segments = 4
        for i, leg_name in enumerate(self._leg_names):
            index = (i * num_segments) + 1
            target_action_t_per_leg[leg_name] = (
                [float(x) for x in action_t[index:(index + num_segments)]]
            )
        message = construct_target_pose(
            time.time(),
            self._are_actions_normalized,
            tendon_slide_action,
            self._leg_names,
            target_action_t_per_leg
            )
        self._locomotion_node.publish_target_pose(topic_prefix, message)

    def publish_training_status(
            self,
            topic_prefix: str,
            training_status: TrainingStatus
            ) -> None:
        """Publish information on the training step."""
        self._locomotion_node.publish_training_status(
            topic_prefix,
            training_status
        )

    def set_target(
            self,
            topic_prefix: str,
            locomotion_target: LocomotionTarget
            ) -> None:
        """Update the target."""
        target_x = locomotion_target.target_x
        target_y = locomotion_target.target_y
        target_theta = locomotion_target.target_theta
        target = [
            target_x,
            target_y,
            target_theta
        ]
        if self._training:
            self._policy_trainer.set_target(topic_prefix, target)
        else:
            self._policy.set_target(target)

    def start_training_episode(self) -> None:
        """Start a new training episode."""
        self.reset()

    def reset(self) -> None:
        """Reset the neural network."""
        self._policy_trainer.start_new_training_episode()
        self._is_resetting = False

    def reset_learned_weights(self) -> None:
        """Back up the current weights and start with new random weights."""
        if self._training:
            self._policy_trainer.reset_checkpoints()
        else:
            self._policy.reset_learned_weights()
