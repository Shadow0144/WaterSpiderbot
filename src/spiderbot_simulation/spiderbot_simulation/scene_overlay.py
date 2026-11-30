"""Overlay for displaying information about a scene."""

import mujoco
from mujoco import MjrContext
from mujoco import MjrRect

import numpy as np

from spiderbot_interfaces.msg import TrainingStatus


class SceneOverlay():
    """Overlay."""

    def __init__(
            self,
            viewer_context: MjrContext,
            viewport: MjrRect,
            topic_prefix: str,
            train_parallel: bool
            ) -> None:
        """Initialize the overlay."""
        self._viewer_context = viewer_context
        self._viewport = viewport
        self._topic_prefix = topic_prefix
        self._train_parallel = train_parallel

        self._displaying_target_number = False
        self._target_number = 0
        self._max_target_number = 0
        self._displaying_step_reward = False
        self._step_reward = 0.0
        self._displaying_episode_reward = False
        self._episode_number = 0
        self._episode_reward = 0.0
        self._displaying_candidate_reward = False
        self._candidate_number = 0
        self._candidate_reward = 0.0
        self._generation_number = 0

        self._display_num_limits = False
        self._num_targets_per_episode = 0
        self._num_episodes_per_candidate = 0
        self._num_candidates_per_generation = 0

        self._displaying_pose_information = False
        self._spiderbot_pose = None
        self._spiderbot_pose_str = None
        self._displaying_target_information = False
        self._target = None
        self._target_str = None
        self._displaying_distance_information = False
        self._distance = None
        self._distance_str = None

        self._reward_component_labels = None
        self._reward_component_values = None

        self._target_reached = False
        self._episode_terminated = False

    def set_training_configuration(
            self,
            num_targets_per_episode: int,
            num_episodes_per_candidate: int,
            num_candidates_per_generation: int
            ) -> None:
        """Set the training configuration for the display."""
        self._display_num_limits = True
        self._num_targets_per_episode = num_targets_per_episode
        self._num_episodes_per_candidate = num_episodes_per_candidate
        self._num_candidates_per_generation = num_candidates_per_generation

    def update_target_number(
            self,
            target_number: int
            ) -> None:
        """Enable displaying the target number and update it."""
        self._displaying_target_number = True
        self._target_number = target_number

    def update_training_status(
            self,
            training_status: TrainingStatus
            ) -> None:
        """Enable displaying the step reward and update it."""
        self._displaying_step_reward = True
        self._step_reward = training_status.step_reward
        self._displaying_episode_reward = True
        self._episode_number = training_status.episode_number
        self._episode_reward = training_status.episode_reward
        if training_status.using_population_training:
            self._displaying_candidate_reward = True
            self._candidate_number = training_status.candidate_number
            self._candidate_reward = training_status.candidate_reward
            self._generation_number = training_status.generation_number
        self._reward_component_labels = (
            training_status.reward_component_labels
        )
        component_values = training_status.reward_component_values
        # Convert to strings with 3 decimal places
        self._reward_component_values = (
            [
                f'{component_value:.3f}'
                for component_value in
                component_values
            ]
        )
        self._target_reached = training_status.target_reached
        self._episode_terminated = training_status.episode_terminated

    def update_spiderbot_pose(
            self,
            spiderbot_pose: list[float]
            ) -> None:
        """Enable displaying the Spiderbots' pose information and update it."""
        self._displaying_pose_information = True
        self._spiderbot_pose = spiderbot_pose
        # Convert to strings with 3 decimal places
        spiderbot_pose_str = (
            [
                f'{spiderbot_pose_value:.3f}'
                for spiderbot_pose_value in
                self._spiderbot_pose
            ]
        )
        self._spiderbot_pose_str = f"[{', '.join(spiderbot_pose_str)}]"
        self._calculate_distance()

    def update_target(
            self,
            target: list[float]
            ) -> None:
        """Enable displaying the targets' information and update it."""
        self._displaying_target_information = True
        self._target = target
        # Convert to strings with 3 decimal places
        target_str = (
            [
                f'{target_value:.3f}'
                for target_value in
                self._target
            ]
        )
        self._target_str = f"[{', '.join(target_str)}]"
        self._calculate_distance()

    def _calculate_distance(self) -> None:
        """Attempt to calculate the distance to the target."""
        if self._spiderbot_pose is not None and self._target is not None:
            self._displaying_distance_information = True
            linear_distance = (
                np.hypot(
                    self._spiderbot_pose[0] - self._target[0],
                    self._spiderbot_pose[1] - self._target[1]
                )
            )
            angular_distance = abs(np.atan2(
                np.sin(self._spiderbot_pose[2] - self._target[2]),
                np.cos(self._spiderbot_pose[2] - self._target[2])
            ))
            self._distance = [linear_distance, angular_distance]
            distance_str = (
                [
                    f'{distance_value:.3f}'
                    for distance_value in
                    self._distance
                ]
            )
            self._distance_str = f"[{', '.join(distance_str)}]"

    def add_overlays(
            self,
            viewer_config: dict[str, bool]
            ) -> None:
        """Add the viewer settings and training overlays to the viewport."""
        if self._train_parallel:
            keybinds = {
                '[<-] Previous Candidate': '',
                '[->] Next Candidate': '',
            }
        else:
            keybinds = {}
        keybinds.update({
            '[f] Toggle Camera Following': '',
            '[r] Reset Camera Transforms': '',
            '[c] Camera Views Visible:': (
                'Enabled'
                if viewer_config['camera_views_visible'] else
                'Disabled'
            ),
            '[j] Joints Visible:': (
                'Enabled'
                if viewer_config['joints_visible'] else
                'Disabled'
            ),
            '[v] Frames Visible:': (
                'Enabled'
                if viewer_config['frames_visible'] else
                'Disabled'
            ),
            '[t] Translucency:': (
                'Enabled'
                if viewer_config['translucency'] else
                'Disabled'
            ),
        })
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL,
            mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT,
            self._viewport,
            '\n'.join(keybinds.keys()),
            '\n'.join(
                [f'{setting}' for setting in keybinds.values()]
            ),
            self._viewer_context
        )

        left_labels = []
        left_values = []

        if self._displaying_target_number:
            left_labels.append('Target number:')
            if not self._display_num_limits:
                left_values.append(f'{self._target_number}')
            else:
                left_values.append(
                    f'{self._target_number} / '
                    f'{self._num_targets_per_episode}'
                )

        if self._displaying_step_reward:
            left_labels.append('Step reward:')
            left_values.append(f'{self._step_reward:.3f}')

        if self._displaying_episode_reward:
            left_labels.append('Episode number:')
            if not self._display_num_limits:
                left_values.append(f'{self._episode_number}')
            else:
                left_values.append(
                    f'{self._episode_number} / '
                    f'{self._num_episodes_per_candidate}'
                )
            left_labels.append('Episode reward:')
            left_values.append(f'{self._episode_reward:.3f}')

        if self._displaying_candidate_reward:
            left_labels.append('Candidate number:')
            if not self._display_num_limits:
                left_values.append(f'{self._candidate_number}')
            else:
                left_values.append(
                    f'{self._candidate_number} / '
                    f'{self._num_candidates_per_generation}'
                )
            left_labels.append('Candidate reward:')
            left_values.append(f'{self._candidate_reward:.3f}')
            left_labels.append('Generation number:')
            left_values.append(f'{self._generation_number}')

        if left_labels and left_values:
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                self._viewport,
                '\n'.join(left_labels),
                '\n'.join(left_values),
                self._viewer_context
            )

        if self._reward_component_labels and self._reward_component_values:
            reward_component_labels = self._reward_component_labels.copy()
            reward_component_values = self._reward_component_values.copy()

            reward_component_labels.append('Target reached:')
            reward_component_values.append(f'{self._target_reached}')
            reward_component_labels.append('Episode terminated:')
            reward_component_values.append(f'{self._episode_terminated}')

            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                self._viewport,
                '\n'.join(reward_component_labels),
                '\n'.join(reward_component_values),
                self._viewer_context
            )

        pose_information_labels = []
        pose_information_values = []
        if (
            self._displaying_pose_information and
            self._spiderbot_pose_str is not None
        ):
            pose_information_labels.append('Spiderbot [x, y, theta]:')
            pose_information_values.append(self._spiderbot_pose_str)
        if (
            self._displaying_target_information and
            self._target_str is not None
        ):
            pose_information_labels.append('Target [x, y, theta]:')
            pose_information_values.append(self._target_str)
        if (
            self._displaying_distance_information and
            self._distance_str is not None
        ):
            pose_information_labels.append('Distance [linear, angular]:')
            pose_information_values.append(self._distance_str)

        if pose_information_labels and pose_information_values:
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                self._viewport,
                '\n'.join(pose_information_labels),
                '\n'.join(pose_information_values),
                self._viewer_context
            )

        if self._train_parallel:
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOP,
                self._viewport,
                self._topic_prefix,
                None,
                self._viewer_context
            )
