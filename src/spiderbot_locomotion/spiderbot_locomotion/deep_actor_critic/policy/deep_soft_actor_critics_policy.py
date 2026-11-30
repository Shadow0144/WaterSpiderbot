"""Locomotion policy based on a Soft Actor-Critics Deep Neural Network."""

import copy
import random
from collections import deque

import numpy as np

from rclpy.impl.rcutils_logger import RcutilsLogger

from spiderbot_interfaces.msg import SpiderbotPose

import torch
from torch import nn

from .training_observation import TrainingObservation
from ..file_managers.model_weights_file_manager import ModelWeightsFileManager
from ..neural_network.deep_actor import DeepActor
from ..neural_network.deep_critic import DeepCritic
from ..reward_functions.canonical_pose_reward_function import (
    CanonicalPoseRewardFunction
)
from ..reward_functions.complex_reward_function import ComplexRewardFunction
from ..reward_functions.training_status import TrainingStatus
from ..utility import construct_input_vector


class DeepSoftActorCriticsPolicy():
    """Provides an action based on the current state."""

    def __init__(
            self,
            logger: RcutilsLogger,
            model_weights_filename: str,
            force_use_pretrained_weights: bool
            ) -> None:
        """Initialize the locomotion neural network."""
        self._logger = logger
        self._model_weights_filename = model_weights_filename
        self._force_use_pretrained_weights = force_use_pretrained_weights

        self._device = (
            torch.accelerator.current_accelerator().type
            if torch.accelerator.is_available() else
            'cpu'
        )

        self._determine_layer_sizes()
        self._create_actor()
        self._create_critics()
        self._loss_function = nn.MSELoss()

        self._model_weights_file_manager = ModelWeightsFileManager(
            model_weights_filename
        )

        use_canonical_pose = True
        if not use_canonical_pose:
            self._reward_function = ComplexRewardFunction(self._logger)
        else:
            self._reward_function = CanonicalPoseRewardFunction(self._logger)

        # Reward horizon scaling
        self._gamma = 0.99

        # Target information
        self._target = None

        self._are_actions_normalized = True

        self._batch_size = 256
        self._buffer_size = 2_048
        self._training_observations = deque(maxlen=self._buffer_size)
        self._current_training_observation = None

        # The frames queue is a buffer (of size k) of past observations
        # to concatenate into a state
        self._frames = deque(maxlen=self._num_frames_k)
        self._reset_frame_queue()

        # Entropy temperature scaling
        self._alpha = 0.2

        # Noise term to prevent log of zero in the Jacobian correction
        self._epsilon = 1e-6

        # Polyak soft update factor
        self._tau = 0.005

    def _determine_layer_sizes(self) -> None:
        """Set all the layer sizes."""
        # Inputs:
        #  dist_x, dist_y,
        #  height,
        #  dist_theta,
        #  roll, pitch, yaw,
        #  body_vx, body_vy, body_vz
        #  body_vrp, body_vrr, body_vry,
        #  tendon_slide_action,
        #  for each leg: # 8
        #   leg_q1, leg_q2, leg_q3, leg_q3,
        #   leg_vq1, leg_vq2, leg_vq3, leg_vq3,
        # Outputs:
        # tendon_slide_action,
        # for each leg: # 8
        #  leg_q1, leg_q2, leg_q3, leg_q4

        self._num_frames_k = 100  # Number of frames in each state

        self._num_actor_inputs = (
            2 +
            1 +
            1 +
            3 +
            3 +
            3 +
            1 +
            (
                8 *
                (
                    4 +
                    4
                )
            )
        )  # 46
        self._num_actor_inputs_k = self._num_actor_inputs * self._num_frames_k
        self._num_actor_feature_hiddens = 512
        self._num_actor_recurrent_hiddens = 256
        self._num_actor_outputs = 1 + (8 * 4)  # 33

        self._num_critic_inputs = (
            self._num_actor_inputs_k + self._num_actor_outputs
        )
        self._num_critic_hiddens = 256
        self._num_critic_outputs = 1

    def _create_actor(self) -> None:
        """Create the Actor and its optimizer."""
        self._actor = DeepActor(
            self._num_actor_inputs_k,  # k frames per state
            self._num_actor_feature_hiddens,
            self._num_actor_outputs
        ).to(self._device)
        self._actor_optimizer = torch.optim.Adam(
            self._actor.parameters(),
            lr=1e-4)
        self._actor.eval()

    def _create_critics(self) -> None:
        """Create the Critic(s), Target Critic(s), and their optimizer(s)."""
        self._critics = [
            DeepCritic(
                self._num_critic_inputs,
                self._num_critic_hiddens,
                self._num_critic_outputs
            ).to(self._device),
            DeepCritic(
                self._num_critic_inputs,
                self._num_critic_hiddens,
                self._num_critic_outputs
            ).to(self._device)
        ]

        self._target_critics = copy.deepcopy(self._critics)
        for target_critic in self._target_critics:
            for parameter in target_critic.parameters():
                parameter.requires_grad = False

        self._critic_optimizers = [
            torch.optim.Adam(
                self._critics[0].parameters(),
                lr=1e-4),
            torch.optim.Adam(
                self._critics[1].parameters(),
                lr=1e-4)
        ]

    def reset(self) -> None:
        """Reset the state."""
        self._target = None
        self._reward_function.set_target(None)

    def get_are_actions_normalized(self) -> bool:
        """Return if the poses are normalized or already scaled."""
        return self._are_actions_normalized

    def _reset_frame_queue(self) -> None:
        """Zero out all the observed frames in the buffer."""
        self._current_training_observation = None
        self._frames.clear()
        empty_observation = torch.zeros(
            (1, self._num_actor_inputs),
            dtype=torch.float32,
            device=self._device
        )
        for _ in range(self._num_frames_k):
            self._frames.append(empty_observation)

    def start_new_training_episode(self) -> None:
        """Reset the internal state variables for the episode."""
        self._current_training_observation = None
        self._reset_frame_queue()
        self._reward_function.start_new_training_episode()

    def _construct_state(
            self,
            spiderbot_pose: SpiderbotPose
            ) -> torch.Tensor:
        """Construct a state vector from the latest observation."""
        frame_t = construct_input_vector(
                self._target,
                spiderbot_pose,
                self._device
        )
        self._frames.append(frame_t)
        state_t = torch.cat(list(self._frames), dim=-1)
        return state_t

    def get_model_weights_file_exists(self) -> bool:
        """Return if the model weights file exists."""
        return self._model_weights_file_manager.get_model_weights_exists()

    def save_model_weights(
            self,
            filename_override: str | None = None
            ) -> None:
        """Save the learned weights to a file."""
        filename = (
            filename_override
            if filename_override else
            self._model_weights_filename
        )
        self._logger.info(f'Saving weights: {filename}')
        try:
            self._model_weights_file_manager.save_model_weights(
                self._actor,
                self._actor_optimizer,
                self._critics,
                self._critic_optimizers,
                filename_override
            )
            self._logger.info(f'Saved weights: {filename}')
        except RuntimeError as e:
            self._logger.warning(f'Failed to save weights: {e}')

    def load_model_weights(
            self,
            filename_override: str | None = None
            ) -> None:
        """Load the learned weights from a file."""
        try:
            # If the force flag is set or there are no trained model weights,
            # use the provided pretrained weights
            load_pretrained = (
                self._force_use_pretrained_weights or
                not self._model_weights_file_manager.get_model_weights_exists()
            )

            # If the pretrained weights should be loaded
            # and there's no filename override,
            # load the pretrained weights;
            # otherwise, load the filename override weights
            # or the training weights
            if load_pretrained and filename_override is None:
                self._logger.info('Loading pretrained weights')
                self._model_weights_file_manager.load_pretrained_model_weights(
                    self._actor,
                    self._actor_optimizer,
                    self._critics,
                    self._critic_optimizers,
                    self._device
                )
            else:
                filename = (
                    filename_override
                    if filename_override else
                    self._model_weights_filename
                )
                self._logger.info(f'Loading weights: {filename}')
                self._model_weights_file_manager.load_model_weights(
                    self._actor,
                    self._actor_optimizer,
                    self._critics,
                    self._critic_optimizers,
                    self._device,
                    filename_override
                )
                self._logger.info(
                    f'Loaded weights: {filename}'
                )
                self.start_new_training_episode()
        except RuntimeError as e:
            self._logger.warning(f'Failed to load weights: {e}')

    def delete_saved_weights(self) -> None:
        """Delete the saved weights file."""
        if self._model_weights_file_manager.get_model_weights_exists():
            self._model_weights_file_manager.delete_model_weights()
            self._logger.info(
                f'Deleted weights: {self._model_weights_filename}'
            )

    def reset_learned_weights(self) -> None:
        """Backup the current weights and start with new random weights."""
        self._model_weights_file_manager.reset_model_weights()
        # Create new actors and critics and optimizers with random weights
        self._create_actor()
        self._create_critics()
        self.start_new_training_episode()

    def set_target(
            self,
            target: list[float]
            ) -> None:
        """Update the target."""
        self._target = target
        self._reward_function.set_target(self._target)

    def select_action(
            self,
            spiderbot_pose: SpiderbotPose,
            deterministic: bool = False
            ) -> np.ndarray | None:
        """Select the next action."""
        if self._target is None:
            return None  # Exit early if there is no target

        state_t = self._construct_state(spiderbot_pose)

        if deterministic:
            action_t_np = self._select_action_deterministic(state_t)
        else:
            action_t_np, _, _ = self._select_action_stochastic(state_t)

        return action_t_np

    def _select_action_deterministic(
            self,
            state_t: torch.Tensor
            ) -> np.ndarray:
        """Select an action deterministically."""
        action_t_np = None
        with torch.no_grad():
            action_distribution_t = self._actor(state_t)
            action_t = action_distribution_t.mean
            bounded_action_t = torch.tanh(action_t)
            action_t_np = bounded_action_t.squeeze(0).cpu().numpy()
        return action_t_np

    def _select_action_stochastic(
            self,
            state_t: torch.Tensor
            ) -> tuple[
                np.ndarray,
                torch.Tensor,
                torch.Tensor
            ]:
        """Select an action stochastically."""
        action_distribution_t = self._actor(state_t)
        action_t = action_distribution_t.sample()
        bounded_action_t = torch.tanh(action_t)
        action_t_np = bounded_action_t.squeeze(0).detach().cpu().numpy()

        log_probability_t = action_distribution_t.log_prob(
            action_t
        ).sum(dim=-1)

        return (
            action_t_np,
            action_t,
            log_probability_t
        )

    def train_step(
            self,
            spiderbot_pose: SpiderbotPose,
            delta_time: float
            ) -> tuple[
                np.ndarray | None,
                TrainingStatus | None
            ]:
        """Perform a single step of training."""
        training_status = TrainingStatus(
            step_reward=0.0,
            target_reached=False,
            episode_terminated=False,
            reward_component_labels=[],
            reward_component_values=[]
        )

        if self._target is None:
            # Return early
            return None, training_status

        state_t = self._construct_state(spiderbot_pose)

        if self._current_training_observation is not None:
            # If there was a previous state,
            # calculate the reward and train the actor-critic
            self._reward_function.compute_step_reward(
                training_status,
                spiderbot_pose,
                delta_time
            )

            # Update the observation with the new state and reward
            # and append it to the list of observations
            self._current_training_observation.update(
                state_t,
                training_status.step_reward,
                training_status.episode_terminated
            )
            self._training_observations.append(
                self._current_training_observation
            )

            if len(self._training_observations) >= self._buffer_size:
                self._train_actor_critic_step()

        self._actor.train()
        action_t_np, action_t, log_probability_t = (
            self._select_action_stochastic(
                state_t
            )
        )

        self._current_training_observation = TrainingObservation(
            state_t,
            action_t,
            log_probability_t
        )

        return action_t_np, training_status

    def _train_actor_critic_step(self) -> None:
        """Perform a batch of Soft Actor-Critic updates."""
        self._actor.train()
        for critic in self._critics:
            critic.train()

        batch_observations = random.sample(
            self._training_observations,
            self._batch_size
        )

        states_t = torch.cat(
            [observation.state_t for observation in batch_observations],
            dim=0
        ).to(self._device).view(self._batch_size, -1)
        actions_t = torch.cat(
            [observation.action_t.view(1, -1)
             for observation in batch_observations],
            dim=0
        ).to(self._device)
        states_tp1 = torch.cat(
            [observation.state_tp1 for observation in batch_observations],
            dim=0
        ).to(self._device).view(self._batch_size, -1)
        rewards_t = torch.tensor(
            [observation.reward_t for observation in batch_observations],
            dtype=torch.float32, device=self._device
        ).unsqueeze(1)
        trainings_done = torch.tensor(
            [observation.episode_terminated
             for observation in batch_observations],
            dtype=torch.float32, device=self._device
        ).unsqueeze(1)

        # Compute Bellman Target (t+1)

        with torch.no_grad():
            action_distributions_tp1 = self._actor(states_tp1)
            actions_tp1 = action_distributions_tp1.sample()
            bounded_pi_actions_tp1 = torch.tanh(actions_tp1)
            log_probability_tp1 = action_distributions_tp1.log_prob(
                bounded_pi_actions_tp1
            ).sum(dim=-1, keepdim=True)

            critic_values_tp1_min = None
            for target_critic in self._target_critics:
                critic_values_tp1 = target_critic(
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

            critic_values_tp1_min -= self._alpha * log_probability_tp1
            target_values = (
                rewards_t + (
                    (1.0 - trainings_done) *
                    self._gamma * critic_values_tp1_min
                )
            )

        # Update Critics

        for critic, critic_optimizer in zip(
            self._critics, self._critic_optimizers
        ):
            critic_values_t = critic(states_t, actions_t)
            critic_losses = self._loss_function(critic_values_t, target_values)
            critic_optimizer.zero_grad()
            critic_losses.backward()

            for name, parameter in critic.named_parameters():
                if parameter.grad is not None and (
                    torch.isnan(parameter.grad).any() or
                    torch.isinf(parameter.grad).any()
                ):
                    raise ValueError(
                        f'NaN/Inf detected in DeepCritic backward pass: {name}'
                    )

            nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
            critic_optimizer.step()

        # Update Actor

        pi_action_distributions_t = self._actor(states_t)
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

        critic_values_t_min = None
        for critic in self._critics:
            pi_critic_values_t = critic(states_t, bounded_pi_actions_t)
            if critic_values_t_min is None:
                critic_values_t_min = pi_critic_values_t
            else:
                critic_values_t_min = (
                    torch.min(critic_values_t_min, pi_critic_values_t)
                )

        actor_losses = (
            self._alpha * pi_log_probabilities_t - critic_values_t_min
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

        # Update target critics with Polyak Averaging
        with torch.no_grad():
            for critic, target_critic in zip(
                    self._critics, self._target_critics
            ):
                for parameter, target_parameter in zip(
                    critic.parameters(), target_critic.parameters()
                ):
                    target_parameter.data.mul_(
                        1.0 - self._tau
                    ).add_(parameter, alpha=self._tau)
