"""A scene containing a simulated world and Spiderbot."""

import mujoco

import numpy as np

from .camera_overlay import CameraOverlay
from .scene_overlay import SceneOverlay


class Scene():
    """Scene class containing a Spiderbot."""

    def __init__(
            self,
            viewer_config,
            viewport,
            topic_prefix,
            simulated_spiderbot,
            train_parallel
            ):
        """Initialize the scene."""
        self._viewport = viewport
        self._topic_prefix = topic_prefix
        self._simulated_spiderbot = simulated_spiderbot
        self._train_parallel = train_parallel

        self._model = simulated_spiderbot.get_model()
        self._data = simulated_spiderbot.get_data()

        if not self._topic_prefix:
            self._topic_prefix = '/'

        self._camera_following = True

        self._default_azimuth = 180
        self._default_elevation = -30
        self._default_distance = 3.0
        self._default_lookat = [0, 0, 0.25]

        self._cam = mujoco.MjvCamera()
        self._opt = mujoco.MjvOption()
        self._scene = mujoco.MjvScene(
            self._model,
            maxgeom=10_000
        )
        self._viewer_context = mujoco.MjrContext(
            self._model,
            mujoco.mjtFontScale.mjFONTSCALE_150
        )

        mujoco.mjv_defaultFreeCamera(
            self._model,
            self._cam
        )

        self._tracking_body_id = (
            self._model.body(f'{self._topic_prefix}cephalothorax').id
        )

        self.reset_camera_transforms()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self._cam.trackbodyid = (self._tracking_body_id)

        self._opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = True
        self._opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = (
            viewer_config['translucency']
        )
        self._opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = (
            viewer_config['joints_visible']
        )
        self._opt.frame = (
            mujoco.mjtFrame.mjFRAME_SITE
            if viewer_config['frames_visible'] else
            mujoco.mjtFrame.mjFRAME_NONE
        )
        self._showing_camera_views = (
            viewer_config['camera_views_visible']
        )

        self._scene_overlay = SceneOverlay(
            self._viewer_context,
            self._viewport,
            self._topic_prefix,
            self._train_parallel
        )

        left_cam_viewport = mujoco.MjrRect(
            left=20,
            bottom=20,
            width=240,
            height=180
        )
        self._left_cam_overlay = CameraOverlay(
            self._model,
            self._data,
            self._viewer_context,
            left_cam_viewport,
            'Left',
            f'{self._topic_prefix}l_eye'
        )
        right_cam_viewport = mujoco.MjrRect(
            left=270,
            bottom=20,
            width=240,
            height=180
        )
        self._right_cam_overlay = CameraOverlay(
            self._model,
            self._data,
            self._viewer_context,
            right_cam_viewport,
            'Right',
            f'{self._topic_prefix}r_eye'
        )

    def set_translucency(self, translucent):
        """Toggle if the models are translucent."""
        self._opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = (
            translucent
        )

    def set_joints_visible(self, joints_visible):
        """Toggle if the model's joints are visible."""
        self._opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = (
            joints_visible
        )

    def set_frames_visible(self, frames_visible):
        """Toggle if the model's frames are visible."""
        self._opt.frame = (
            mujoco.mjtFrame.mjFRAME_SITE
            if frames_visible else
            mujoco.mjtFrame.mjFRAME_NONE
        )

    def set_camera_views_visible(self, camera_views_visible):
        """Toggle if the camera overlays are visible."""
        self._showing_camera_views = camera_views_visible

    def toggle_camera_following(self):
        """Toggle if the camera is following the Spiderbot."""
        self._camera_following = not self._camera_following
        if self._camera_following:
            self._cam.type = (
                mujoco.mjtCamera.mjCAMERA_TRACKING
            )
            self._cam.trackbodyid = (
                self._tracking_body_id
            )
        else:
            self._cam.type = (
                mujoco.mjtCamera.mjCAMERA_FREE
            )

    def reset_camera_transforms(self):
        """Reset the camera's position and orientation."""
        self._cam.azimuth = self._default_azimuth
        self._cam.elevation = self._default_elevation
        self._cam.distance = self._default_distance
        self._cam.lookat[:] = self._default_lookat

    def set_training_configuration(
            self,
            num_targets_per_episode,
            num_episodes_per_candidate,
            num_candidates_per_generation,
            ):
        """Set the training configuration for the display."""
        self._scene_overlay.set_training_configuration(
            num_targets_per_episode,
            num_episodes_per_candidate,
            num_candidates_per_generation
        )

    def update_target_number(self, target_number):
        """Enable displaying the target number and update it."""
        self._scene_overlay.update_target_number(
            target_number
        )

    def update_training_status(self, training_status_msg):
        """Enable displaying the step reward and update it."""
        self._scene_overlay.update_training_status(
            training_status_msg
        )

    def update_spiderbot_pose(self, spiderbot_pose_msg):
        """Enable displaying the Spiderbots' pose information and update it."""
        body_odometry = spiderbot_pose_msg.body_odometry
        body_pose = body_odometry.pose.pose.position
        body_orientation = body_odometry.pose.pose.orientation
        qx = body_orientation.x
        qy = body_orientation.y
        qz = body_orientation.z
        qw = body_orientation.w
        yaw = np.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        spiderbot_pose = [
            body_pose.x,
            body_pose.y,
            yaw
        ]
        self._scene_overlay.update_spiderbot_pose(
                spiderbot_pose
        )

    def update_target(self, target_msg):
        """Enable displaying the targets' information and update it."""
        target = [
            target_msg.target_x,
            target_msg.target_y,
            target_msg.target_theta
        ]
        self._scene_overlay.update_target(
            target
        )

    def update_scene(self, viewer_config):
        """Update and render the scene."""
        mujoco.mjv_updateScene(
            self._model,
            self._data,
            self._opt,
            None,
            self._cam,
            mujoco.mjtCatBit.mjCAT_ALL,
            self._scene
        )

        mujoco.mjr_render(
            self._viewport,
            self._scene,
            self._viewer_context
        )

        if self._showing_camera_views:
            self._left_cam_overlay.add_overlay()
            self._right_cam_overlay.add_overlay()

        self._scene_overlay.add_overlays(viewer_config)
