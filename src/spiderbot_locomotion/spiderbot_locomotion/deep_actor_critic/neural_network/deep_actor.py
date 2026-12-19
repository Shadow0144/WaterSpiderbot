"""Locomotion Actor and optimizer."""

from typing import Iterator

import numpy as np

import torch
from torch import Tensor
from torch import nn
from torch.distributions import Normal
from torch.nn import Module
from torch.nn import Parameter
from torch.optim import Adam
from torch.optim import Optimizer

from .actor_network import ActorNetwork


class DeepActor():
    """Locomotion Actor and optimizer."""

    def __init__(
            self,
            num_inputs: int,
            num_feature_hiddens: int,
            num_outputs: int,
            device: str
            ) -> None:
        """Initialize the Actor, optimizer, etc."""
        self._num_inputs = num_inputs
        self._num_feature_hiddens = num_feature_hiddens
        self._num_outputs = num_outputs
        self._device = device

        self._actor = ActorNetwork(
            self._num_inputs,
            self._num_feature_hiddens,
            self._num_outputs
        ).to(self._device)
        self._actor_optimizer = Adam(
            self._actor.parameters(),
            lr=1e-4)
        self._actor.eval()

        # Noise term to prevent log of zero in the Jacobian correction
        self._epsilon = 1e-6

    def get_actor(self) -> Module:
        """Return the actor network."""
        return self._actor

    def get_actor_optimizer(self) -> Optimizer:
        """Return the actor optimizer."""
        return self._actor_optimizer

    def parameters(self) -> Iterator[Parameter]:
        """Return the neural network's parameters."""
        return self._actor.parameters()

    def named_parameters(self) -> Iterator[tuple[str, Parameter]]:
        """Return the neural network's named parameters."""
        return self._actor.named_parameters()

    def forward(self, state_t: Tensor) -> Normal:
        """Forward pass."""
        action_distribution_t = self._actor(state_t)
        return action_distribution_t

    def bounded_forward(
            self,
            state_t: Tensor,
            deterministic: bool = False,
            no_grad: bool = False
            ) -> tuple[
                np.ndarray,
                Tensor,
                Tensor | None
            ]:
        """Bounded forward pass."""
        if no_grad:
            with torch.no_grad():
                action_distribution_t = self._actor.forward(state_t)
        else:
            action_distribution_t = self._actor.forward(state_t)

        if deterministic:
            action_t = action_distribution_t.mean
        else:
            action_t = action_distribution_t.sample()
        bounded_action_t = torch.tanh(action_t)
        bounded_action_t_np = (
            bounded_action_t.squeeze(0).detach().cpu().numpy()
        )

        if deterministic:
            log_probability_t = None
        else:
            jacobian_correction_t = torch.log(
                torch.clamp(1.0 - bounded_action_t.pow(2), min=self._epsilon)
            )
            log_probability_t = (
                action_distribution_t.log_prob(action_t) -
                jacobian_correction_t
            ).sum(dim=-1, keepdim=True)

        return (
            bounded_action_t_np,
            bounded_action_t,
            log_probability_t
        )

    def evaluate(self) -> None:
        """Set the neural network to evaluation mode."""
        self._actor.eval()

    def train(self, mode: bool = True) -> None:
        """Set the neural network to training mode."""
        self._actor.train(mode)

    def get_bounded_actions_and_probabilities(
            self,
            states_t: Tensor
            ) -> tuple[Tensor, Tensor]:
        """Get adjusted forward pass tensors for training."""
        pi_action_distributions_t = self._actor.forward(states_t)
        pi_actions_t = pi_action_distributions_t.rsample()
        bounded_pi_actions_t = torch.tanh(pi_actions_t)
        jacobian_correction_t = torch.log(
            torch.clamp(1.0 - bounded_pi_actions_t.pow(2), self._epsilon)
        )
        corrected_pi_action_distributions_t = (
            pi_action_distributions_t.log_prob(
                pi_actions_t
            ) - jacobian_correction_t
        )
        pi_log_probabilities_t = (
            corrected_pi_action_distributions_t.sum(dim=-1, keepdim=True)
        )

        return (bounded_pi_actions_t, pi_log_probabilities_t)

    def calculate_losses_and_step(
            self,
            alpha: float,
            pi_log_probabilities_t: Tensor,
            critic_values_t_min: Tensor
            ) -> None:
        """Calculate the loss and optimize the network by one batch step."""
        actor_losses = (
            alpha * pi_log_probabilities_t - critic_values_t_min
        ).mean()
        self._actor_optimizer.zero_grad()
        actor_losses.backward()

        for name, parameter in self._actor.named_parameters():
            if parameter.grad is not None and (
                torch.isnan(parameter.grad).any() or
                torch.isinf(parameter.grad).any()
            ):
                raise ValueError(
                    f'NaN/Inf detected in DeepActor backward pass: {name}'
                )

        nn.utils.clip_grad_norm_(self._actor.parameters(), max_norm=1.0)
        self._actor_optimizer.step()
