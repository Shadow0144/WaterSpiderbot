"""Training candidate."""

import numpy as np

from rclpy.impl.rcutils_logger import RcutilsLogger

from spiderbot_interfaces.msg import SpiderbotPose

from .deep_soft_actor_critics_policy import DeepSoftActorCriticsPolicy
from ..reward_functions.training_status import TrainingStatus


class Candidate:
    """Record of the candidate's topic_prefix, filename, and total reward."""

    def __init__(
            self,
            logger: RcutilsLogger,
            topic_prefix: str,
            filename: str,
            candidate_reward: float,
            candidate_number: int
            ) -> None:
        """Initialize internal state."""
        self._logger = logger
        self._topic_prefix = topic_prefix
        self._filename = filename
        self._candidate_reward = candidate_reward
        self._policy = DeepSoftActorCriticsPolicy(
            self._logger,
            self._filename,
            False
        )
        self._candidate_number = candidate_number
        self._episode_terminated = False

    def get_candidate_number(self) -> int:
        """Return the candidate number."""
        return self._candidate_number

    def get_topic_prefix(self) -> str:
        """Return the topic prefix."""
        return self._topic_prefix

    def get_are_actions_normalized(self) -> bool:
        """Return if the angles are pre-scaled or require scaling."""
        if self._policy:
            return self._policy.get_are_actions_normalized()
        else:
            return False

    def get_candidate_reward(self) -> float:
        """Get the candidate reward."""
        return self._candidate_reward

    def set_candidate_reward(self, reward: float) -> None:
        """Set the candidate reward."""
        self._candidate_reward = reward

    def increase_candidate_reward(self, additional_reward: float) -> None:
        """Increase the candidate reward."""
        self._candidate_reward += additional_reward

    def get_model_weights_filename(self) -> str:
        """Return the model weights filename."""
        return self._filename

    def set_model_weights_filename(self, filename: str) -> None:
        """Set the model weights filename."""
        self._filename = filename

    def get_model_weights_file_exists(self) -> bool:
        """Return if the weight file exists for this candidate."""
        try:
            if self._policy:
                return self._policy.get_model_weights_file_exists()
        except RuntimeError as e:
            self._logger.error(f'Failed to check model weights file: {e}')

    def save_model_weights(self, filename_override: str | None = None) -> None:
        """Save the model weights."""
        try:
            if self._policy:
                self._policy.save_model_weights(filename_override)
        except RuntimeError as e:
            self._logger.error(f'Failed to save model weights: {e}')

    def load_model_weights(self, filename_override: str | None = None) -> None:
        """Load the model weights."""
        try:
            if self._policy:
                self._policy.load_model_weights(filename_override)
        except (RuntimeError, FileNotFoundError) as e:
            self._logger.error(f'Failed to load model weights: {e}')

    def delete_model_weights(self) -> None:
        """Delete the model weights file."""
        try:
            if self._policy:
                self._policy.delete_saved_weights()
        except (RuntimeError, FileNotFoundError) as e:
            self._logger.error(f'Failed to delete model weights: {e}')

    def start_new_training_episode(self) -> None:
        """Start another training episode."""
        if self._policy:
            self._policy.start_new_training_episode()
        self._episode_terminated = False

    def set_target(
            self,
            target: list[float]
            ) -> None:
        """Set the target for the policy to approach."""
        if self._policy:
            self._policy.set_target(target)

    def train_step(
            self,
            spiderbot_pose: SpiderbotPose,
            delta_time: float
            ) -> tuple[
                np.ndarray[float] | None,
                TrainingStatus | None
            ]:
        """Perform a single training step."""
        if self._policy and not self._episode_terminated:
            action_t, training_status = self._policy.train_step(
                spiderbot_pose,
                delta_time
            )
            self._episode_terminated = training_status.episode_terminated
            return action_t, training_status
        else:
            return None, None
