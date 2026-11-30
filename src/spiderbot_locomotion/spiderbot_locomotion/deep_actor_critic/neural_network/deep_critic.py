"""Locomotion Critic using a Deep Neural Network."""

import torch
from torch import nn


class DeepCritic(nn.Module):
    """Locomotion Critic using a Deep Neural Network."""

    def __init__(
            self,
            num_inputs: int,
            num_hiddens: int,
            num_outputs: int
            ):
        """Initialize the Critic."""
        super().__init__()

        self._num_inputs = num_inputs
        self._num_hiddens = num_hiddens
        self._num_outputs = num_outputs

        self._critic = nn.Sequential(
            nn.Linear(
                self._num_inputs,
                self._num_hiddens
            ),
            nn.ReLU(),
            nn.Linear(
                self._num_hiddens,
                self._num_hiddens
            ),
            nn.SELU(),
            nn.Linear(
                self._num_hiddens,
                self._num_outputs
            )
        )

    def forward(
            self,
            state_t: torch.Tensor,
            action_t: torch.Tensor | None = None
            ) -> torch.Tensor:
        """Forward pass."""
        if action_t is None:
            critic_input = state_t
        else:
            critic_input = torch.cat([state_t, action_t], dim=-1)

        critic_value_t = self._critic(critic_input)

        return critic_value_t
