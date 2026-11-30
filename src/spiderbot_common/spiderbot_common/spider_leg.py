"""Common class for a spider leg."""

import mujoco
from mujoco import (
    MjData,
    MjModel
)

import numpy as np

from .converters import matrix_to_rpy
from .converters import rpy_to_matrix


class SpiderLeg:
    """Common class for a spider leg."""

    def __init__(
            self,
            leg_id: str,
            segment_lengths: list[float],
            model: MjModel,
            data: MjData,
            topic_prefix: str = ''
            ) -> None:
        """Initialize a spider leg."""
        self._leg_id = leg_id
        self._segment_lengths = segment_lengths
        self._model = model
        self._data = data

        self._servo_coxa_actuator_id = self._model.actuator(
            f'{topic_prefix}servo_' + self._leg_id + '_coxa_pitch').id
        self._servo_femur_actuator_id = self._model.actuator(
            f'{topic_prefix}servo_' + self._leg_id + '_femur_pitch').id
        self._servo_tibia_actuator_id = self._model.actuator(
            f'{topic_prefix}servo_' + self._leg_id + '_tibia_pitch').id
        self._servo_tarsus_actuator_id = self._model.actuator(
            f'{topic_prefix}servo_' + self._leg_id + '_tarsus_pitch').id

        coxa_joint_id = self._model.joint(
            f'{topic_prefix}{self._leg_id}_cephalothorax_coxa_joint').id
        femur_joint_id = self._model.joint(
            f'{topic_prefix}{self._leg_id}_coxa_femur_joint').id
        tibia_joint_id = self._model.joint(
            f'{topic_prefix}{self._leg_id}_femur_tibia_joint').id
        tarsus_joint_id = self._model.joint(
            f'{topic_prefix}{self._leg_id}_tibia_tarsus_joint').id
        self._leg_joint_ids = [
            coxa_joint_id, femur_joint_id, tibia_joint_id, tarsus_joint_id
        ]

        self._joint_limits = {}
        for joint_id in self._leg_joint_ids:
            self._joint_limits[joint_id] = self._model.jnt_range[joint_id]

        coxa_joint_dofadr = self._model.jnt_dofadr[coxa_joint_id]
        femur_joint_dofadr = self._model.jnt_dofadr[femur_joint_id]
        tibia_joint_dofadr = self._model.jnt_dofadr[tibia_joint_id]
        tarsus_joint_dofadr = self._model.jnt_dofadr[tarsus_joint_id]

        coxa_joint_qposadr = self._model.jnt_qposadr[coxa_joint_id]
        femur_joint_qposadr = self._model.jnt_qposadr[femur_joint_id]
        tibia_joint_qposadr = self._model.jnt_qposadr[tibia_joint_id]
        tarsus_joint_qposadr = self._model.jnt_qposadr[tarsus_joint_id]

        self._leg_dof_adrs = [
            coxa_joint_dofadr,
            femur_joint_dofadr,
            tibia_joint_dofadr,
            tarsus_joint_dofadr
        ]
        self._leg_qpos_adrs = [
            coxa_joint_qposadr,
            femur_joint_qposadr,
            tibia_joint_qposadr,
            tarsus_joint_qposadr
        ]

        self._coxa_actuator_limits = np.radians(
            self._model.actuator_ctrlrange[self._servo_coxa_actuator_id]
        )
        self._femur_actuator_limits = np.radians(
            self._model.actuator_ctrlrange[self._servo_femur_actuator_id]
        )
        self._tibia_actuator_limits = np.radians(
            self._model.actuator_ctrlrange[self._servo_tibia_actuator_id]
        )
        self._tarsus_actuator_limits = np.radians(
            self._model.actuator_ctrlrange[self._servo_tarsus_actuator_id]
        )

        self._leg_actuator_limits = [
            self._coxa_actuator_limits,
            self._femur_actuator_limits,
            self._tibia_actuator_limits,
            self._tarsus_actuator_limits
        ]

        self._coxa_actuator_limit_low = self._coxa_actuator_limits[0]
        self._femur_actuator_limit_low = self._femur_actuator_limits[0]
        self._tibia_actuator_limit_low = self._tibia_actuator_limits[0]
        self._tarsus_actuator_limit_low = self._tarsus_actuator_limits[0]

        self._coxa_actuator_limit_high = self._coxa_actuator_limits[1]
        self._femur_actuator_limit_high = self._femur_actuator_limits[1]
        self._tibia_actuator_limit_high = self._tibia_actuator_limits[1]
        self._tarsus_actuator_limit_high = self._tarsus_actuator_limits[1]

        self._coxa_actuator_limit_half_range = 0.5 * (
            self._coxa_actuator_limit_high - self._coxa_actuator_limit_low
        )
        self._femur_actuator_limit_half_range = 0.5 * (
            self._femur_actuator_limit_high - self._femur_actuator_limit_low
        )
        self._tibia_actuator_limit_half_range = 0.5 * (
            self._tibia_actuator_limit_high - self._tibia_actuator_limit_low
        )
        self._tarsus_actuator_limit_half_range = 0.5 * (
            self._tarsus_actuator_limit_high - self._tarsus_actuator_limit_low
        )

        self._coxa_body_id = self._model.body(
            f'{topic_prefix}{self._leg_id}_coxa'
        ).id

        self._leg_base_site_id = self._model.site(
            f'{topic_prefix}{self._leg_id}_leg_base'
        ).id
        self._claw_tip_site_id = self._model.site(
            f'{topic_prefix}{self._leg_id}_claw_tip'
        ).id

        target_mocap_body_id = self._model.body(
            f'{topic_prefix}{self._leg_id}_target'
        ).id
        self._target_geom_id = self._model.body_geomadr[target_mocap_body_id]
        self._target_mocap_id = self._model.body_mocapid[target_mocap_body_id]

        self._mocap_target_visible = True
        self.set_mocap_target_visible(False)  # Disable by default

        # Kinematics controls
        self._max_step = 0.05  # Max change in distance per control iteration
        self._max_dq_rad = 0.1  # Max change in angle per control iteration
        self._damping = 0.02  # Base damping factor
        self._filter_alpha = 0.3  # Low-pass filter for smoothing
        # Maintain a history to smooth next movements
        self._q_target = self._data.qpos[self._leg_qpos_adrs].copy()
        self._q_cmd_filtered = self._q_target.copy()

    def reset_leg(self) -> None:
        """Reset the leg to its initial state."""
        self.set_mocap_target_visible(False)
        self._q_target - self._data.qpos[self._leg_qpos_adrs].copy()
        self._q_cmd_filtered = self._q_target.copy()

    def scale_action_to_range(
            self,
            action: float,
            range_low: float,
            half_range: float
            ) -> float:
        """Scale up the action in the range [-1, 1] to the full range."""
        return (range_low + ((action + 1.0) * half_range))

    def set_coxa_target_angle(self, target_angle: float) -> None:
        """Set the target angle for the coxa joint."""
        self._data.ctrl[self._servo_coxa_actuator_id] = target_angle

    def set_femur_target_angle(self, target_angle: float) -> None:
        """Set the target angle for the femur joint."""
        self._data.ctrl[self._servo_femur_actuator_id] = target_angle

    def set_tibia_target_angle(self, target_angle: float) -> None:
        """Set the target angle for the tibia joint."""
        self._data.ctrl[self._servo_tibia_actuator_id] = target_angle

    def set_tarsus_target_angle(self, target_angle: float) -> None:
        """Set the target angle for the tarsus joint."""
        self._data.ctrl[self._servo_tarsus_actuator_id] = target_angle

    def set_leg_target_angles(
            self,
            coxa_target_angle: float,
            femur_target_angle: float,
            tibia_target_angle: float,
            tarsus_target_angle: float
            ) -> None:
        """Set the target angles for the leg joints."""
        self.set_coxa_target_angle(coxa_target_angle)
        self.set_femur_target_angle(femur_target_angle)
        self.set_tibia_target_angle(tibia_target_angle)
        self.set_tarsus_target_angle(tarsus_target_angle)

    def set_leg_actions(
            self,
            coxa_action: float,
            femur_action: float,
            tibia_action: float,
            tarsus_action: float
            ) -> None:
        """Actions are in the range [-1, 1] and need to be scaled up."""
        coxa_target_angle = self.scale_action_to_range(
            coxa_action,
            self._coxa_actuator_limit_low,
            self._coxa_actuator_limit_half_range
        )
        femur_target_angle = self.scale_action_to_range(
            femur_action,
            self._femur_actuator_limit_low,
            self._femur_actuator_limit_half_range
        )
        tibia_target_angle = self.scale_action_to_range(
            tibia_action,
            self._tibia_actuator_limit_low,
            self._tibia_actuator_limit_half_range
        )
        tarsus_target_angle = self.scale_action_to_range(
            tarsus_action,
            self._tarsus_actuator_limit_low,
            self._tarsus_actuator_limit_half_range
        )
        self.set_leg_target_angles(
            coxa_target_angle,
            femur_target_angle,
            tibia_target_angle,
            tarsus_target_angle
        )

    def get_qposes(self) -> np.ndarray:
        """Return the qposes of all actuators."""
        return self._data.qpos[self._leg_qpos_adrs]

    def get_qvels(self) -> np.ndarray:
        """Return the qvels of all actuators."""
        return self._data.qvel[self._leg_dof_adrs]

    def get_leg_base_xyz(self) -> np.ndarray:
        """Return the position of the leg base."""
        return self._data.site_xpos[self._leg_base_site_id]

    def get_leg_base_rotation_matrix(self) -> np.ndarray:
        """Return the rotation matrix the leg base."""
        mat = self._data.site_xmat[self._leg_base_site_id].reshape(3, 3)
        return mat

    def get_leg_base_rpy(self) -> list[float]:
        """Return the roll, pitch, and yaw of the leg base."""
        mat = self.get_leg_base_rotation_matrix()
        return matrix_to_rpy(mat)

    def get_claw_xyz(self) -> np.ndarray:
        """Return the position of the claw."""
        return self._data.site_xpos[self._claw_tip_site_id]

    def get_claw_rpy(self) -> list[float]:
        """Return the roll, pitch, and yaw of the claw."""
        mat = self._data.site_xmat[self._claw_tip_site_id].reshape(3, 3)
        return matrix_to_rpy(mat)

    def get_torque(self) -> float:
        """Get the estimated torque of the actuators."""
        coxa_torque = abs(
            self._data.actuator_force[self._servo_coxa_actuator_id]
        )
        femur_torque = abs(
            self._data.actuator_force[self._servo_femur_actuator_id]
        )
        tibia_torque = abs(
            self._data.actuator_force[self._servo_tibia_actuator_id]
        )
        tarsus_torque = abs(
            self._data.actuator_force[self._servo_tarsus_actuator_id]
        )
        total_torque = sum([
            coxa_torque,
            femur_torque,
            tibia_torque,
            tarsus_torque
        ])
        return total_torque

    def set_mocap_target_visible(
            self,
            visible: bool
            ) -> None:
        """Toggle if the targets are visible."""
        if self._mocap_target_visible != visible:
            self._mocap_target_visible = visible
            alpha = 1.0 if visible else 0.0  # 0.75 if visible else 0.0
            self._model.geom_rgba[self._target_geom_id, 3] = alpha

    def set_mocap_target(
            self,
            mocap_target_local: list[float]
            ) -> None:
        """Set the target angles for the leg joints."""
        leg_base_pos = self.get_leg_base_xyz()
        leg_base_rot = self.get_leg_base_rotation_matrix()
        mocap_target_world = (
            leg_base_pos + (leg_base_rot @ np.asarray(mocap_target_local))
        )
        self._data.mocap_pos[self._target_mocap_id] = mocap_target_world

    # target_xyz is a vector of the target x, y, and z position
    # target_rpy is desired the roll, pitch, and yaw of the end effector
    # relative is if the the target is relative to the leg base or not
    # max_ik_iterations is the maximum number of iterations to do while
    # solving the ik
    def move_claw_to_cartesian(
            self,
            target_xyz: list[float],
            target_rpy: list[float] | None = None,
            relative: bool = True,
            max_ik_iterations: int = 5
            ) -> None:
        """Move the tip of a leg to a point in Cartesian space."""
        # q_target = q_current + J^-1_p(x_target - x_current)
        # J is the Jacobian
        # q is the angles
        # x is the positions

        has_target_orientation = target_rpy is not None

        weight_pos = 1.0
        weight_rot = 0.2

        # Transform the targets into the correct space
        if relative:
            r_leg_base = (
                self._data.site(self._leg_base_site_id).xmat.reshape(3, 3)
            )
            leg_base_xyz = self._data.site(self._leg_base_site_id).xpos
            self._data.mocap_pos[self._target_mocap_id] = (
                leg_base_xyz + (r_leg_base @ target_xyz)
            )
        else:
            self._data.mocap_pos[self._target_mocap_id] = target_xyz
        if has_target_orientation:
            r_target_local = rpy_to_matrix(target_rpy)
            if relative:
                r_target_world = r_leg_base @ r_target_local
            else:
                r_target_world = r_target_local

        q_original = self._data.qpos[self._leg_qpos_adrs].copy()
        q_sol = q_original.copy()

        jac_p = np.zeros((3, self._model.nv))
        jac_r = np.zeros((3, self._model.nv))

        # Loop through solving the ik, this will help ensure the legs are able
        # to resist gravity without jittering around
        for _ in range(max_ik_iterations):
            # Set the virtual state and run forward kinematics
            self._data.qpos[self._leg_qpos_adrs] = q_sol
            mujoco.mj_kinematics(self._model, self._data)

            current_xyz = self._data.site(
                self._claw_tip_site_id
            ).xpos.copy()
            current_rpy = self._data.site(
                self._claw_tip_site_id
            ).xmat.reshape(3, 3)

            # Get the Jacobian and then filter for the actuators we care about
            mujoco.mj_jacSite(
                self._model,
                self._data,
                jac_p,
                jac_r,
                self._claw_tip_site_id
            )
            j_p = jac_p[:, self._leg_dof_adrs]
            j_r = jac_r[:, self._leg_dof_adrs]

            if relative:  # Move into relative space
                current_xyz = r_leg_base.T @ (current_xyz - leg_base_xyz)
                j_p = r_leg_base.T @ j_p
                j_r = r_leg_base.T @ j_r

            # Clamp the distance the leg attempts to travel
            delta_xyz = np.asarray(target_xyz) - current_xyz
            distance = np.linalg.norm(delta_xyz)
            if distance < 1e-4:
                break  # We've converged
            elif distance > self._max_step:
                # Avoid traveling too far in one step
                delta_xyz = delta_xyz * (self._max_step / distance)

            if has_target_orientation:
                if relative:
                    r_curr_eval = r_leg_base.T @ current_rpy
                    r_target_eval = r_target_local
                else:
                    r_curr_eval = current_rpy
                    r_target_eval = r_target_world

                r_err = r_target_eval @ r_curr_eval.T
                delta_r = 0.5 * np.array([
                    r_err[2, 1] - r_err[1, 2],
                    r_err[0, 2] - r_err[2, 0],
                    r_err[1, 0] - r_err[0, 1]
                ])
                distance_r = np.linalg.norm(delta_r)
                if distance_r > 0.1:
                    delta_r = delta_r * (0.1 / distance_r)
            else:
                delta_r = np.zeros(3)
                weight_rot = 0.0

            # Stack the vectors
            j_full = np.vstack(
                [weight_pos * j_p,
                 weight_rot * j_r]
            )
            delta_full = np.hstack(
                [weight_pos * delta_xyz,
                 weight_rot * delta_r]
            )

            # Boost damping factor when determinant is too small
            jt_j = j_full.T @ j_full
            det_j = np.abs(np.linalg.det(jt_j))
            lambda_damping = self._damping + (0.05 if det_j < 1e-3 else 0.0)

            # Damped pseudo-inverse matrix
            j_inv = np.linalg.inv(jt_j + (lambda_damping**2) * np.eye(3))
            j_pinv = j_inv @ j_full.T

            # Compute step and update solution
            if not has_target_orientation:
                # Pull joints towards middle of joint limits
                mid_limits = np.array([
                    0.5 *
                    (
                        self._joint_limits[joint_id][0] +
                        self._joint_limits[joint_id][1]
                    )
                    for joint_id in self._leg_joint_ids
                ])
                null_space_bias = 0.01 * (mid_limits - q_sol)
                null_projection = np.eye(3) - (j_pinv @ j_full)
                delta_q = (
                    j_pinv @ delta_full + (null_projection @ null_space_bias)
                )
            else:
                delta_q = j_pinv @ delta_full
            delta_q = np.clip(delta_q, -self._max_dq_rad, self._max_dq_rad)
            q_sol += delta_q

            # Clamp solution to joint limits
            for i, joint_id in enumerate(self._leg_joint_ids):
                q_sol[i] = np.clip(
                    q_sol[i],
                    self._joint_limits[joint_id][0],
                    self._joint_limits[joint_id][1]
                )

        # Restore the legs after the calculations
        self._data.qpos[self._leg_qpos_adrs] = q_original
        mujoco.mj_kinematics(self._model, self._data)

        self._q_target = q_sol.copy()

        # Apply low-pass filter to remove actuator steps
        self._q_cmd_filtered = (self._filter_alpha * self._q_target) + (
            (1.0 - self._filter_alpha) * self._q_cmd_filtered
        )

        self.set_leg_targets(
            self._q_cmd_filtered[0],
            self._q_cmd_filtered[1],
            self._q_cmd_filtered[2]
        )
