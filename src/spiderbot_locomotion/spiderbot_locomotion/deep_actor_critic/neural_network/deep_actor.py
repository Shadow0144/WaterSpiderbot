"""Locomotion Actor using a Deep Neural Network."""

import torch
from torch import nn
from torch.distributions import Normal


class DeepActor(nn.Module):
    """Locomotion Actor using a Deep Neural Network."""

    def __init__(
            self,
            num_inputs: int,
            num_feature_hiddens: int,
            num_outputs: int
            ) -> None:
        """Initialize the Actor."""
        super().__init__()

        self._num_inputs = num_inputs
        self._num_feature_hiddens = num_feature_hiddens
        self._num_outputs = num_outputs

        self._feature_extractor = nn.Sequential(
            nn.Linear(
                self._num_inputs,
                self._num_feature_hiddens
            ),
            nn.SELU(),
            nn.Linear(
                self._num_feature_hiddens,
                self._num_feature_hiddens
            ),
            nn.Sigmoid(),
            nn.Linear(
                self._num_feature_hiddens,
                self._num_feature_hiddens
            ),
            nn.SELU()
        )

        self._actor_mean = nn.Linear(
            self._num_feature_hiddens,
            self._num_outputs
        )
        self._actor_log_std = nn.Parameter(torch.zeros(self._num_outputs))

    def forward(self, state_t: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # Get the features of the current state
        features_t = self._feature_extractor(state_t)

        # Get a distribution of possible actions (actuator angles) to take
        mean_t = self._actor_mean(features_t)
        log_std_t = torch.clamp(self._actor_log_std, min=-20, max=2)
        std_t = torch.exp(log_std_t)

        if torch.isnan(mean_t).any() or torch.isinf(mean_t).any():
            raise ValueError(
                f'NaN/Inf detected in DeepActor forward pass mean_t: {mean_t}'
            )

        if torch.isnan(std_t).any() or torch.isinf(std_t).any():
            raise ValueError(
                f'NaN/Inf detected in DeepActor forward pass std_t: {std_t}'
            )

        action_distribution_t = Normal(mean_t, std_t)

        return action_distribution_t
