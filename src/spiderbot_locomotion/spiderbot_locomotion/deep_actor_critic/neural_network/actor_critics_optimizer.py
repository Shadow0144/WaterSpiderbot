"""Batch optimizer for a set of Actor and Critics."""

import random
from collections import deque

import torch
from torch import Tensor

from .deep_actor import DeepActor
from .deep_critic import DeepCritic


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

    def construct_tensors(
            self,
            training_observations: deque,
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

    def train_step(
            self,
            actor: DeepActor,
            critics: list[DeepCritic],
            training_observations: deque,
            device: str
            ) -> None:
        """Perform one batched training update on the Actor and Critics."""
        actor.train()
        for critic in critics:
            critic.train()

        (
            states_t,
            actions_t,
            states_tp1,
            rewards_t,
            trainings_done
        ) = self.construct_tensors(training_observations, device)

        # Compute Bellman Target (t+1)

        target_values = None
        with torch.no_grad():
            # Get the next action
            bounded_pi_actions_tp1, log_probabilities_tp1 = (
                actor.get_bounded_actions_and_probabilities(states_tp1)
            )

            # Get the minimum
            critic_values_tp1_min = None
            for critic in critics:
                critic_values_tp1 = critic.get_target_critic().forward(
                    states_tp1, bounded_pi_actions_tp1
                )
                if critic_values_tp1_min is None:
                    critic_values_tp1_min = critic_values_tp1
                else:
                    critic_values_tp1_min = (
                        torch.min(
                            critic_values_tp1_min, critic_values_tp1
                        )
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

        critic_values_t_min = None
        for critic in critics:
            pi_critic_values_t = critic.forward(states_t, bounded_pi_actions_t)
            if critic_values_t_min is None:
                critic_values_t_min = pi_critic_values_t
            else:
                critic_values_t_min = (
                    torch.min(critic_values_t_min, pi_critic_values_t)
                )

        actor.calculate_losses_and_step(
            pi_log_probabilities_t,
            critic_values_t_min
        )

        # Update Target Critics with Polyak Averaging

        with torch.no_grad():
            for critic in critics:
                critic.update_target_critic()
