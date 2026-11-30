"""Base policy training class with population-based selection."""

from abc import ABC, abstractmethod
from datetime import datetime

import numpy as np

from rclpy.impl.rcutils_logger import RcutilsLogger

from spiderbot_interfaces.msg import SpiderbotPose

from .file_managers.checkpoint_file_manager import CheckpointFileManager
from .policy.candidate import Candidate
from .policy.deep_soft_actor_critics_policy import DeepSoftActorCriticsPolicy
from .reward_functions.training_status import TrainingStatus


class AbstractPolicyTrainer(ABC):
    """Abstract base class for training policies."""

    def __init__(
            self,
            logger: RcutilsLogger,
            candidate_topic_prefixes: list[str],
            num_episodes_per_candidate: int,
            autosave_checkpoints: bool = True
            ) -> None:
        """Initialize the class."""
        self._logger = logger
        self._candidate_topic_prefixes = candidate_topic_prefixes
        self._num_episodes_per_candidate = num_episodes_per_candidate
        self._num_candidates_per_generation = len(
            self._candidate_topic_prefixes
        )
        self._autosave_checkpoints = autosave_checkpoints

        self._checkpoint_file_manager = CheckpointFileManager()
        self._model_weights_filename = 'model_weights.pt'

        self._episode_number = 0
        self._candidate_index = 0
        self._generation_number = 1

        self._episode_reward = 0.0

        self._candidates = {}
        self._generate_candidates()

    def _generate_candidates(self) -> None:
        """Create all the candidates in the generation."""
        # Candidate topic prefixes determine the name and number of
        # candidates, but they will not be used in the topics themselves
        for index, topic_prefix in enumerate(self._candidate_topic_prefixes):
            self._candidates[topic_prefix] = (
                Candidate(
                    self._logger,
                    topic_prefix,
                    self._create_candidate_filename(topic_prefix),
                    0.0,
                    (index + 1)
                    )
                )

    def _create_candidate_filename(
            self,
            topic_prefix: str
            ) -> str:
        """Create a candidate filename from the system clock."""
        candidate_name = topic_prefix[:-1]  # Remove the '/'
        candidate_time = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        candidate_filename = (
            f'{candidate_name}_{candidate_time}.pt'
        )
        return candidate_filename

    @abstractmethod
    def get_are_actions_normalized(self) -> bool:
        """Return if the actions are pre-scaled or require scaling."""
        pass

    def get_population_checkpoint_exists(self) -> bool:
        """Get if the population checkpoint file exists."""
        return self._checkpoint_file_manager.get_population_checkpoint_exists()

    def save_population_checkpoint(self) -> None:
        """Save the current state of the population training."""
        self._logger.info('Saving population')
        for candidate in self._candidates.values():
            candidate.save_model_weights()
        try:
            self._checkpoint_file_manager.save_population_checkpoint(
                self._candidates.values(),
                self._episode_number,
                self._candidate_index,
                self._generation_number
            )
            self._logger.info('Saved population')
        except RuntimeError as e:
            self._logger.warning(f'Failed to save population: {e}')

    def load_population_checkpoint(self) -> None:
        """Load a population training state."""
        try:
            self._logger.info('Loading population')
            if not self.get_population_checkpoint_exists():
                self._logger.warning(
                    'Population checkpoint file not found'
                )
                return  # Return early if no checkpoint exists

            (
                candidate_filenames,
                candidate_rewards,
                episode_number,
                self._candidate_index,
                self._generation_number
            ) = (
                self._checkpoint_file_manager.load_population_checkpoint()
            )
            # The current episode will be incremented immediately so subtract 1
            self._episode_number = episode_number - 1

            if (
                len(candidate_filenames) != len(self._candidates) or
                len(candidate_rewards) != len(self._candidates)
            ):
                raise RuntimeError('Candidate count does not match')

            for c, candidate in enumerate(self._candidates.values()):
                candidate.set_model_weights_filename(candidate_filenames[c])
                candidate.set_candidate_reward(candidate_rewards[c])
                if candidate.get_model_weights_file_exists():
                    candidate.load_model_weights()

            self._logger.info('Loaded population')
        except (RuntimeError, FileNotFoundError) as e:
            self._logger.warning(f'Failed to load population: {e}')

    def delete_population_checkpoint(self) -> None:
        """Delete a population checkpoint file."""
        if self._checkpoint_file_manager.get_population_checkpoint_exists():
            self._checkpoint_file_manager.delete_population_checkpoint()
            self._logger.info('Deleted population checkpoint')
            for candidate in self._candidates.values():
                candidate.delete_model_weights()

    @abstractmethod
    def _get_candidate(
            self,
            topic_prefix: str
            ) -> Candidate | None:
        """Get the current candidate if there is one."""
        pass

    def get_policy(
            self,
            topic_prefix: str
            ) -> DeepSoftActorCriticsPolicy:
        """Get the current policy."""
        return self._get_candidate(topic_prefix).policy

    def set_target(
            self,
            topic_prefix: str,
            target: list[float]
            ) -> None:
        """Set the target for the policy to approach."""
        candidate = self._get_candidate(topic_prefix)
        if candidate:
            candidate.set_target(target)

    def train_step(
            self,
            topic_prefix: str,
            spiderbot_pose: SpiderbotPose,
            delta_time: float
            ) -> tuple[
                np.ndarray | None,
                TrainingStatus | None
            ]:
        """Perform a single training step."""
        candidate = self._get_candidate(topic_prefix)
        if not candidate:
            return None, None

        action_t, training_status = (
            candidate.train_step(spiderbot_pose, delta_time)
        )

        if action_t is None or training_status is None:
            return None, None

        # Add the reward to the episode
        self._episode_reward += training_status.step_reward
        training_status.episode_number = self._episode_number
        training_status.episode_reward = self._episode_reward

        # Add the reward to the candidate
        candidate_reward = 0.0
        candidate.increase_candidate_reward(
            training_status.step_reward
        )
        candidate_reward = candidate.get_candidate_reward()

        # Fill in more of the reward information object
        training_status.candidate_reward = candidate_reward
        training_status.num_episodes_per_candidate = (
            self._num_episodes_per_candidate
        )
        training_status.candidate_number = candidate.get_candidate_number()
        training_status.num_candidates_per_generation = (
            self._num_candidates_per_generation
        )
        training_status.generation_number = self._generation_number

        return action_t, training_status

    @abstractmethod
    def start_new_training_episode(self) -> None:
        """Start another training episode or move to the next candidate."""
        pass

    def _generate_next_generation(self) -> None:
        """Select the best member of the population and re-seed using that."""
        # Find the candidate with the highest candidate reward to be the
        # parent of the next generation
        self._candidate_index = 0
        self._episode_number = 1
        self._generation_number += 1

        best_candidate = None
        if self._candidates:
            highest_candidate_reward = float('-inf')
            for candidate in self._candidates.values():
                candidate_reward = candidate.get_candidate_reward()
                if candidate_reward > highest_candidate_reward:
                    best_candidate = candidate
                    highest_candidate_reward = candidate_reward

        if best_candidate:
            self._logger.info(
                f'Starting new generation from '
                f'{best_candidate.get_topic_prefix()} '
                f'[{best_candidate.get_model_weights_filename()}]'
            )
            best_candidate.save_model_weights(
                filename_override=self._model_weights_filename
            )

            # Delete the old candidate files
            for candidate in self._candidates.values():
                candidate.delete_model_weights()

            self._generate_candidates()
            for candidate in self._candidates.values():
                candidate.load_model_weights(
                    filename_override=self._model_weights_filename
                )
