"""Locomotion Critic, Target Critic, and optimizer."""

import copy
from typing import Iterator

import torch
from torch import Tensor
from torch import nn
from torch.nn import Module
from torch.nn import Parameter
from torch.optim import Adam
from torch.optim import Optimizer

from .critic_network import CriticNetwork


class DeepCritic():
    """Locomotion Critic, Target Critic, and optimizer."""

    def __init__(
            self,
            num_inputs: int,
            num_hiddens: int,
            num_outputs: int,
            device: str
            ):
        """Initialize the networks, optimizer, etc."""
        super().__init__()

        self._num_inputs = num_inputs
        self._num_hiddens = num_hiddens
        self._num_outputs = num_outputs
        self._device = device

        self._critic = CriticNetwork(
            self._num_inputs,
            self._num_hiddens,
            self._num_outputs
        ).to(self._device)

        self._target_critic = copy.deepcopy(self._critic)
        for parameter in self._target_critic.parameters():
            parameter.requires_grad = False

        self._critic_optimizer = Adam(
            self._critic.parameters(), lr=1e-4
        )

        self._loss_function = nn.MSELoss()

        # Entropy temperature scaling
        self._alpha = 0.2

        # Polyak soft update factor
        self._tau = 0.005

    def get_critic(self) -> Module:
        """Return the critic network."""
        return self._critic

    def get_critic_optimizer(self) -> Optimizer:
        """Return the critic optimizer."""
        return self._critic_optimizer

    def get_target_critic(self) -> Module:
        """Return the target critic network."""
        return self._target_critic

    def parameters(self) -> Iterator[Parameter]:
        """Return the neural network's parameters."""
        return self._actor.parameters()

    def named_parameters(self) -> Iterator[tuple[str, Parameter]]:
        """Return the neural network's named parameters."""
        return self._actor.named_parameters()

    def forward(
            self,
            state_t: Tensor,
            action_t: Tensor | None = None
            ) -> Tensor:
        """Forward pass."""
        critic_value_t = self._critic(state_t, action_t)
        return critic_value_t

    def evaluate(self) -> None:
        """Set the neural network to evaluation mode."""
        self._critic.eval()

    def train(self, mode: bool = False) -> None:
        """Set the neural network to training mode."""
        self._critic.train(mode)

    def train_step(
            self,
            states_t: Tensor,
            actions_t: Tensor,
            target_values: Tensor
            ) -> None:
        """Optimize the Critic network by one batch step."""
        critic_values_t = self._critic.forward(states_t, actions_t)
        critic_losses = self._loss_function(critic_values_t, target_values)
        self._critic_optimizer.zero_grad()
        critic_losses.backward()

        for name, parameter in self._critic.named_parameters():
            if parameter.grad is not None and (
                torch.isnan(parameter.grad).any() or
                torch.isinf(parameter.grad).any()
            ):
                raise ValueError(
                    f'NaN/Inf detected in DeepCritic backward pass: {name}'
                )

        nn.utils.clip_grad_norm_(self._critic.parameters(), max_norm=1.0)
        self._critic_optimizer.step()

    def update_target_critic(
            self
            ) -> None:
        """Update the target critic using Polyak Averaging."""
        for parameter, target_parameter in zip(
            self._critic.parameters(), self._target_critic.parameters()
        ):
            target_parameter.data.mul_(
                1.0 - self._tau
            ).add_(parameter, alpha=self._tau)
