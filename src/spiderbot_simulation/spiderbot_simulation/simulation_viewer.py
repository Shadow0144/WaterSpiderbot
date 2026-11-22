"""Viewer for rendering a Spiderbot simulation."""

import json
import time
from pathlib import Path

import glfw

import mujoco

from .scene import Scene


class SimulationViewer():
    """Window and viewer for a Spiderbot simulation."""

    def __init__(
            self,
            logger,
            topic_prefixes,
            simulated_spiderbots,
            train_parallel
            ):
        """Initialize the window and viewer."""
        self._logger = logger
        self._topic_prefixes = topic_prefixes
        self._simulated_spiderbots = simulated_spiderbots
        self._train_parallel = train_parallel

        if not self._topic_prefixes or not self._simulated_spiderbots:
            raise RuntimeError(
                'There must be at least one topic and spiderbot'
            )

        target_fps = 60.0
        self._render_interval = 1.0 / target_fps
        self._last_render_time = time.time()

        self._current_topic_index = 0

        glfw.init()
        self._window = glfw.create_window(
            1200,
            900,
            'Spiderbot Simulation',
            None,
            None
        )
        glfw.make_context_current(self._window)
        glfw.swap_interval(0)

        self._config_path = Path('viewer_config.json')
        self._load_viewer_config()

        width, height = glfw.get_framebuffer_size(self._window)
        viewport = mujoco.MjrRect(0, 0, width, height)
        self._num_scenes = len(self._topic_prefixes)
        self._scenes = {}
        for topic_prefix in self._topic_prefixes:
            if topic_prefix in self._simulated_spiderbots.keys():
                self._scenes[topic_prefix] = Scene(
                    self._viewer_config,
                    viewport,
                    topic_prefix,
                    self._simulated_spiderbots[topic_prefix],
                    self._train_parallel
                )

        self._mouse_button_left_pressed = False
        self._mouse_button_middle_pressed = False
        self._mouse_button_right_pressed = False
        self._mouse_last_x = 0
        self._mouse_last_y = 0

        glfw.set_cursor_pos_callback(
            self._window, self._mouse_move_callback
        )
        glfw.set_mouse_button_callback(
            self._window, self._mouse_button_callback
        )
        glfw.set_scroll_callback(
            self._window, self._mouse_scroll_callback
        )
        glfw.set_key_callback(
            self._window, self._key_callback
        )

    def destroy(self):
        """Destroy the window and terminate glfw."""
        if self._window:
            glfw.destroy_window(self._window)
        glfw.terminate()

    def is_running(self):
        """Return True if the window is not ready to close."""
        return not glfw.window_should_close(self._window)

    def _save_viewer_config(self):
        """Save the configuration to the JSON config file."""
        with open(self._config_path, 'w') as config_file:
            json.dump(self._viewer_config, config_file)

    def _load_viewer_config(self):
        """Load the configuration from the JSON config file."""
        self._viewer_config = {
            'translucency': False,
            'joints_visible': False,
            'frames_visible': False,
            'camera_views_visible': False
        }

        if not self._config_path.exists():
            return

        try:
            with open(self._config_path) as config_file:
                self._viewer_config = json.load(config_file)
        except (json.JSONDecodeError, IOError) as e:
            self._logger.error(f'{e}')

    def _mouse_move_callback(self, window, xpos, ypos):
        """Handle mouse move actions in the window."""
        mouse_dx = xpos - self._mouse_last_x
        mouse_dy = ypos - self._mouse_last_y
        self._mouse_last_x = xpos
        self._mouse_last_y = ypos

        if not (
            self._mouse_button_left_pressed or
            self._mouse_button_middle_pressed or
            self._mouse_button_right_pressed
        ):
            return

        width, height = glfw.get_window_size(window)
        if width <= 0 or height <= 0:
            return

        mod_shift = (glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS or
                     glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS)

        if self._mouse_button_right_pressed:
            action = (
                mujoco.mjtMouse.mjMOUSE_MOVE_H
                if mod_shift else
                mujoco.mjtMouse.mjMOUSE_MOVE_V
            )
        elif self._mouse_button_left_pressed:
            action = (
                mujoco.mjtMouse.mjMOUSE_ROTATE_H
                if mod_shift else
                mujoco.mjtMouse.mjMOUSE_ROTATE_V
            )
        elif self._mouse_button_middle_pressed:
            action = mujoco.mjtMouse.mjMOUSE_ZOOM

        current_scene = self._get_current_scene()
        mujoco.mjv_moveCamera(
            current_scene.model,
            int(action),
            mouse_dx / width,
            mouse_dy / height,
            current_scene.cam
        )

    def _mouse_button_callback(self, window, button, action, mods):
        """Handle mouse button actions in the window."""
        self._mouse_button_left_pressed = (
            glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT)
            == glfw.PRESS
        )
        self._mouse_button_middle_pressed = (
            glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE)
            == glfw.PRESS
        )
        self._mouse_button_right_pressed = (
            glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT)
            == glfw.PRESS
        )
        self._mouse_last_x, self._mouse_last_y = glfw.get_cursor_pos(window)

    def _mouse_scroll_callback(self, window, x_offset, y_offset):
        """Handle mouse scroll in the window."""
        current_scene = self._get_current_scene()
        mujoco.mjv_moveCamera(
            current_scene.model,
            int(mujoco.mjtMouse.mjMOUSE_ZOOM),
            0,
            -0.05 * y_offset,
            current_scene.cam
        )

    def _key_callback(self, window, key, scancode, action, mods):
        """Handle key events in the window."""
        if action == glfw.PRESS:
            if key == glfw.KEY_LEFT:
                # Decrease the scene index
                self._current_topic_index = (
                    (self._current_topic_index - 1) % self._num_scenes
                )  # Python will preserve the sign of the divisor
            if key == glfw.KEY_RIGHT:
                # Increase the scene index
                self._current_topic_index = (
                    (self._current_topic_index + 1) % self._num_scenes
                )
            elif key == glfw.KEY_T:
                # Toggle translucency
                self._viewer_config['translucency'] = (
                    not self._viewer_config['translucency']
                )
                for scene in self._scenes.values():
                    scene.set_translucency(
                        self._viewer_config['translucency']
                    )
                self._save_viewer_config()
            elif key == glfw.KEY_J:
                # Toggle joint visibility
                self._viewer_config['joints_visible'] = (
                    not self._viewer_config['joints_visible']
                )
                for scene in self._scenes.values():
                    scene.set_joints_visible(
                        self._viewer_config['joints_visible']
                    )
                self._save_viewer_config()
            elif key == glfw.KEY_V:
                # Toggle frame visibility
                self._viewer_config['frames_visible'] = (
                    not self._viewer_config['frames_visible']
                )
                for scene in self._scenes.values():
                    scene.set_frames_visible(
                        self._viewer_config['frames_visible']
                    )
                self._save_viewer_config()
            elif key == glfw.KEY_C:
                # Toggle camera view visibility
                self._viewer_config['camera_views_visible'] = (
                    not self._viewer_config['camera_views_visible']
                )
                for scene in self._scenes.values():
                    scene.set_camera_views_visible(
                        self._viewer_config['camera_views_visible']
                    )
                self._save_viewer_config()
            elif key == glfw.KEY_F:
                # Follow camera tracking/following
                current_scene = self._get_current_scene()
                current_scene.toggle_camera_following()
            elif key == glfw.KEY_R:
                # Reset the camera transforms
                current_scene = self._get_current_scene()
                current_scene.reset_camera_transforms()

    def _get_current_scene(self):
        """Shorthand for getting the current scene."""
        return self._scenes[self._topic_prefixes[self._current_topic_index]]

    def set_training_configuration(
            self,
            num_targets_per_episode,
            num_episodes_per_candidate,
            num_candidates_per_generation,
            ):
        """Set the training configuration for the display."""
        for scene in self._scenes.values():
            scene.set_training_configuration(
                num_targets_per_episode,
                num_episodes_per_candidate,
                num_candidates_per_generation
            )

    def update_target_number(self, topic_prefix, target_number):
        """Enable displaying the target number and update it."""
        if topic_prefix in self._scenes.keys():
            self._scenes[topic_prefix].update_target_number(target_number)

    def update_training_status(self, topic_prefix, training_status_msg):
        """Enable displaying the step reward and update it."""
        if topic_prefix in self._scenes.keys():
            self._scenes[topic_prefix].update_training_status(
                training_status_msg
            )

    def update_spiderbot_pose(self, topic_prefix, spiderbot_pose):
        """Enable displaying the Spiderbots' pose information and update it."""
        if topic_prefix in self._scenes.keys():
            self._scenes[topic_prefix].update_spiderbot_pose(
                spiderbot_pose
            )

    def update_target(self, topic_prefix, target):
        """Enable displaying the targets' information and update it."""
        if topic_prefix in self._scenes.keys():
            self._scenes[topic_prefix].update_target(
                target
            )

    def update(self, current_timestamp):
        """Update the render if enough time has elapsed."""
        delta_time = current_timestamp - self._last_render_time
        if delta_time >= self._render_interval:
            self._last_render_time = current_timestamp

            self._get_current_scene().update_scene(self._viewer_config)

            glfw.swap_buffers(self._window)
            glfw.poll_events()
