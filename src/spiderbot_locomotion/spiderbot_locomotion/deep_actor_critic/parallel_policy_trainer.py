"""Parallel policy training class with population-based selection."""

from rclpy.impl.rcutils_logger import RcutilsLogger

from .abstract_policy_trainer import AbstractPolicyTrainer
from .policy.candidate import Candidate


class ParallelPolicyTrainer(AbstractPolicyTrainer):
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

    def get_are_actions_normalized(self) -> bool:
        """Return if the angles are pre-scaled or require scaling."""
        normalized = False
        for candidate in self._candidates.values():
            normalized &= candidate.get_are_actions_normalized()
        return normalized

    def _get_candidate(
            self,
            topic_prefix: str
            ) -> Candidate | None:
        """Get the topic candidate if there is one."""
        if topic_prefix in self._candidates.keys():
            return self._candidates[topic_prefix]
        else:
            return None

    def start_new_training_episode(self) -> None:
        """Start another training episode or move to the next candidate."""
        self._episode_number += 1
        self._episode_reward = 0.0
        self._episode_terminated = False

        if self._episode_number > self._num_episodes_per_candidate:
            self._generate_next_generation()

        for candidate in self._candidates.values():
            candidate.start_new_training_episode()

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
