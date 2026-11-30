"""A scene containing a simulated world and Spiderbot."""

import mujoco
from mujoco import MjModel
from mujoco import MjrRect
from mujoco import MjvCamera

import numpy as np

from spiderbot_interfaces.msg import LocomotionTarget
from spiderbot_interfaces.msg import SpiderbotPose
from spiderbot_interfaces.msg import TrainingStatus

from .camera_overlay import CameraOverlay
from .scene_overlay import SceneOverlay
from .simulated_spiderbot import SimulatedSpiderbot


class Scene():
    """Scene class containing a Spiderbot."""

    def __init__(
            self,
            viewer_config: dict[str, bool],
            viewport: MjrRect,
            topic_prefix: str,
            simulated_spiderbot: SimulatedSpiderbot,
            train_parallel: bool
            ) -> None:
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

        self._camera = mujoco.MjvCamera()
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
            self._camera
        )

        self._tracking_body_id = (
            self._model.body(f'{self._topic_prefix}cephalothorax').id
        )

        self.reset_camera_transforms()
        self._camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self._camera.trackbodyid = (self._tracking_body_id)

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

    def get_model(self) -> MjModel:
        """Get the model used by the scene."""
        return self._model

    def get_camera(self) -> MjvCamera:
        """Get the camera used by the scene."""
        return self._camera

    def set_translucency(
            self,
            translucent: bool
            ) -> None:
        """Toggle if the models are translucent."""
        self._opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = (
            translucent
        )

    def set_joints_visible(
            self,
            joints_visible: bool
            ) -> None:
        """Toggle if the model's joints are visible."""
        self._opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = (
            joints_visible
        )

    def set_frames_visible(
            self,
            frames_visible: bool
            ) -> None:
        """Toggle if the model's frames are visible."""
        self._opt.frame = (
            mujoco.mjtFrame.mjFRAME_SITE
            if frames_visible else
            mujoco.mjtFrame.mjFRAME_NONE
        )

    def set_camera_views_visible(
            self,
            camera_views_visible: bool
            ) -> None:
        """Toggle if the camera overlays are visible."""
        self._showing_camera_views = camera_views_visible

    def toggle_camera_following(self) -> None:
        """Toggle if the camera is following the Spiderbot."""
        self._camera_following = not self._camera_following
        if self._camera_following:
            self._camera.type = (
                mujoco.mjtCamera.mjCAMERA_TRACKING
            )
            self._camera.trackbodyid = (
                self._tracking_body_id
            )
        else:
            self._camera.type = (
                mujoco.mjtCamera.mjCAMERA_FREE
            )

    def reset_camera_transforms(self) -> None:
        """Reset the camera's position and orientation."""
        self._camera.azimuth = self._default_azimuth
        self._camera.elevation = self._default_elevation
        self._camera.distance = self._default_distance
        self._camera.lookat[:] = self._default_lookat

    def set_training_configuration(
            self,
            num_targets_per_episode: int,
            num_episodes_per_candidate: int,
            num_candidates_per_generation: int,
            ) -> None:
        """Set the training configuration for the display."""
        self._scene_overlay.set_training_configuration(
            num_targets_per_episode,
            num_episodes_per_candidate,
            num_candidates_per_generation
        )

    def update_target_number(
            self,
            target_number: int
            ) -> None:
        """Enable displaying the target number and update it."""
        self._scene_overlay.update_target_number(
            target_number
        )

    def update_training_status(
            self,
            training_status: TrainingStatus
            ) -> None:
        """Enable displaying the step reward and update it."""
        self._scene_overlay.update_training_status(
            training_status
        )

    def update_spiderbot_pose(
            self,
            spiderbot_pose: SpiderbotPose
            ):
        """Enable displaying the Spiderbots' pose information and update it."""
        body_odometry = spiderbot_pose.body_odometry
        body_pose = body_odometry.pose.pose.position
        body_orientation = body_odometry.pose.pose.orientation
        qx = body_orientation.x
        qy = body_orientation.y
        qz = body_orientation.z
        qw = body_orientation.w
        yaw = np.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        spiderbot_pose_list = [
            body_pose.x,
            body_pose.y,
            yaw
        ]
        self._scene_overlay.update_spiderbot_pose(
                spiderbot_pose_list
        )

    def update_target(
            self,
            locomotion_target: LocomotionTarget
            ) -> None:
        """Enable displaying the targets' information and update it."""
        target = [
            locomotion_target.target_x,
            locomotion_target.target_y,
            locomotion_target.target_theta
        ]
        self._scene_overlay.update_target(
            target
        )

    def update_scene(
            self,
            viewer_config: dict[str, bool]
            ) -> None:
        """Update and render the scene."""
        mujoco.mjv_updateScene(
            self._model,
            self._data,
            self._opt,
            None,
            self._camera,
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
