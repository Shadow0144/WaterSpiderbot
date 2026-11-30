"""Renders what a camera views over the main scene."""

import mujoco
from mujoco import MjData
from mujoco import MjModel
from mujoco import MjrContext
from mujoco import MjrRect


class CameraOverlay():
    """Overlay for rendering a camera's view."""

    def __init__(
            self,
            model: MjModel,
            data: MjData,
            viewer_context: MjrContext,
            viewport: MjrRect,
            camera_name: str,
            camera_id: int
            ) -> None:
        """Initialize the overlay."""
        self._model = model
        self._data = data
        self._viewer_context = viewer_context
        self._viewport = viewport
        self._camera_name = camera_name
        self._camera_id = camera_id

        self._scene = mujoco.MjvScene(self._model, maxgeom=1000)
        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._cam.fixedcamid = mujoco.mj_name2id(
            self._model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            self._camera_id
        )

        self._opt = mujoco.MjvOption()

    def add_overlay(self) -> None:
        """Draw the camera overlay over the scene."""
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

        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL,
            mujoco.mjtGridPos.mjGRID_TOPLEFT,
            self._viewport,
            self._camera_name,
            None,
            self._viewer_context
        )
