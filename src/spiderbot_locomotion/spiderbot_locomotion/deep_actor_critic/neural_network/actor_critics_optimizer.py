"""Batch optimizer for a set of Actor and Critics."""

import random
from collections import deque

import torch
from torch import Tensor

from .deep_actor import DeepActor
from .deep_critic import DeepCritic
from ..policy.training_observation import TrainingObservation


class ActorCriticsOptimizer():
    """Batch optimizer for a set of Actor and Critics."""

    def __init__(
            self,
            batch_size: int
            ) -> None:
        """Initialize the optimizer."""
        self._batch_size = batch_size

        # Entropy temperature scaling
        self._alpha = 0.2

        # Reward horizon scaling
        self._gamma = 0.99

    def _construct_tensors(
            self,
            training_observations: deque[TrainingObservation],
            device: str
            ) -> tuple[
                Tensor,
                Tensor,
                Tensor,
                Tensor,
                Tensor
            ]:
        """Convert a batch of observations into tensors for the networks."""
        batch_observations = random.sample(
            training_observations,
            self._batch_size
        )

        states_t = torch.cat(
            [observation.state_t for observation in batch_observations],
            dim=0
        ).to(device).view(self._batch_size, -1)
        actions_t = torch.cat(
            [observation.action_t.view(1, -1)
                for observation in batch_observations],
            dim=0
        ).to(device)
        states_tp1 = torch.cat(
            [observation.state_tp1 for observation in batch_observations],
            dim=0
        ).to(device).view(self._batch_size, -1)
        rewards_t = torch.tensor(
            [observation.reward_t for observation in batch_observations],
            dtype=torch.float32, device=device
        ).unsqueeze(1)
        trainings_done = torch.tensor(
            [observation.episode_terminated
                for observation in batch_observations],
            dtype=torch.float32, device=device
        ).unsqueeze(1)

        return (
            states_t,
            actions_t,
            states_tp1,
            rewards_t,
            trainings_done
        )

    def _get_minimum_critic_value(
            self,
            critics: list[DeepCritic],
            use_target_critics: bool,
            states: Tensor,
            actions: Tensor
            ) -> Tensor:
        """Get the minimum critic value from a set of Critics."""
        # There must be at least one Critic
        if use_target_critics:
            critic_values_min = critics[0].get_target_critic().forward(
                        states, actions
                    )
        else:
            critic_values_min = critics[0].get_critic().forward(
                states, actions
            )
        for critic in critics[1:]:
            if use_target_critics:
                critic_value = critic.get_target_critic().forward(
                    states, actions
                )
            else:
                critic_value = critic.get_critic().forward(
                    states, actions
                )
            critic_values_min = torch.min(critic_values_min, critic_value)
        return critic_values_min

    def train_step(
            self,
            actor: DeepActor,
            critics: list[DeepCritic],
            training_observations: deque[TrainingObservation],
            device: str
            ) -> None:
        """Perform one batched training update on the Actor and Critics."""
        if not critics:
            return  # Return early if there is not at least one Critic

        actor.train()
        for critic in critics:
            critic.train()

        (
            states_t,
            actions_t,
            states_tp1,
            rewards_t,
            trainings_done
        ) = self._construct_tensors(training_observations, device)

        # Compute Bellman Target (t+1)

        target_values = None
        with torch.no_grad():
            # Get the next action
            bounded_pi_actions_tp1, log_probabilities_tp1 = (
                actor.get_bounded_actions_and_probabilities(states_tp1)
            )

            # Get the minimum critic value for time = t + 1
            critic_values_tp1_min = self._get_minimum_critic_value(
                critics, True, states_tp1, bounded_pi_actions_tp1
            )

            # Add the adjustments
            critic_values_tp1_min -= self._alpha * log_probabilities_tp1
            target_values = (
                rewards_t + (
                    (1.0 - trainings_done) *
                    self._gamma * critic_values_tp1_min
                )
            )

        # Update Critics

        for critic in critics:
            critic.train_step(states_t, actions_t, target_values)

        # Update Actor

        bounded_pi_actions_t, pi_log_probabilities_t = (
            actor.get_bounded_actions_and_probabilities(states_t)
        )

        # Get the minimum critic value for time = t
        critic_values_t_min = self._get_minimum_critic_value(
            critics, False, states_t, bounded_pi_actions_t
        )

        actor.calculate_losses_and_step(
            self._alpha,
            pi_log_probabilities_t,
            critic_values_t_min
        )

        # Update Target Critics with Polyak Averaging

        with torch.no_grad():
            for critic in critics:
                critic.update_target_critic()
