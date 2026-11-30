"""Series policy training class with population-based selection."""

from rclpy.impl.rcutils_logger import RcutilsLogger

from .abstract_policy_trainer import AbstractPolicyTrainer
from .policy.candidate import Candidate


class SeriesPolicyTrainer(AbstractPolicyTrainer):
    """Train policies and select the best-performing candidates as seeds."""

    def __init__(
            self,
            logger: RcutilsLogger,
            candidate_topic_prefixes: list[str],
            num_episodes_per_candidate: int,
            autosave_checkpoints: bool = True
            ):
        """Initialize the class."""
        super().__init__(
            logger,
            candidate_topic_prefixes,
            num_episodes_per_candidate,
            autosave_checkpoints
        )

        self._candidate_index = 0

    def get_are_actions_normalized(self) -> bool:
        """Return if the angles are pre-scaled or require scaling."""
        candidate = self._get_candidate(None)
        if candidate:
            return candidate.get_are_actions_normalized()
        else:
            return False

    def _get_candidate(
            self,
            topic_prefix: str
            ) -> Candidate:
        """Get the current candidate if there is one."""
        return self._candidates[
            self._candidate_topic_prefixes[self._candidate_index]
        ]

    def start_new_training_episode(self) -> None:
        """Start another training episode or move to the next candidate."""
        self._episode_number += 1
        self._episode_reward = 0.0
        self._episode_terminated = False

        if (
            self._num_candidates_per_generation > 1 and
            self._episode_number > self._num_episodes_per_candidate
        ):
            self._move_to_next_candidate()

        candidate = self._get_candidate(None)
        if candidate:
            candidate.start_new_training_episode()
        else:
            self._logger.error('Failed to start training episode')
            return

        if self._num_candidates_per_generation > 1:
            self._logger.info(
                f'Starting training episode '
                f'({self._episode_number}/'
                f'{self._num_episodes_per_candidate})'
            )
        else:
            self._logger.info(
                f'Starting training episode '
                f'({self._episode_number})'
            )

        # Save a checkpoint
        if self._autosave_checkpoints:
            self.save_population_checkpoint()

    def _move_to_next_candidate(self) -> None:
        """Create a new candidate or a new population."""
        self._episode_number = 1
        self._candidate_index += 1

        # Check if we have enough candidates to advance the population
        if self._candidate_index >= self._num_candidates_per_generation:
            self._generate_next_generation()
            self._logger.info(
                f'Starting new generation '
                f'({self._generation_number})'
            )

        self._logger.info(
            f'Training candidate '
            f'({self._candidate_index + 1}/'
            f'{self._num_candidates_per_generation})'
        )
