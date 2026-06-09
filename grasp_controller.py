"""Grasp controller for FR3 robot arm with gripper.

Controls the Franka gripper (two finger joints) and manages rope grasping
by tracking the offset between the gripper and a rope segment, then applying
forces to maintain that offset during transport.
"""

import numpy as np
import mujoco


class GraspController:
    """Controller for gripper open/close and rope grasp management.

    Parameters
    ----------
    model : mujoco.MjModel
        MuJoCo model containing the FR3 arm, gripper, and rope.
    data : mujoco.MjData
        MuJoCo data instance (modified in-place during control).
    """

    # Gripper configuration
    FINGER_ACTUATOR_NAMES = ("finger_actuator1", "finger_actuator2")
    FINGER_OPEN_POS = 0.04  # meters
    FINGER_CLOSE_POS = 0.0  # meters
    GRASP_DISTANCE_THRESHOLD = 0.03  # meters - max distance to consider grasped

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        # Resolve gripper actuator IDs
        self._finger_act1_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.FINGER_ACTUATOR_NAMES[0]
        )
        self._finger_act2_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.FINGER_ACTUATOR_NAMES[1]
        )
        if self._finger_act1_id < 0:
            raise ValueError(
                f"Actuator '{self.FINGER_ACTUATOR_NAMES[0]}' not found in model"
            )
        if self._finger_act2_id < 0:
            raise ValueError(
                f"Actuator '{self.FINGER_ACTUATOR_NAMES[1]}' not found in model"
            )

        # Grasp state
        self.is_grasped = False
        self._grasp_segment_idx = None
        self._grasp_offset = None  # offset from rope segment to gripper at grasp time

    # ------------------------------------------------------------------
    # Gripper control
    # ------------------------------------------------------------------

    def open_gripper(self):
        """Open the gripper to the fully open position (0.04m)."""
        self.data.ctrl[self._finger_act1_id] = self.FINGER_OPEN_POS
        self.data.ctrl[self._finger_act2_id] = self.FINGER_OPEN_POS

    def close_gripper(self):
        """Close the gripper to the fully closed position (0.0m)."""
        self.data.ctrl[self._finger_act1_id] = self.FINGER_CLOSE_POS
        self.data.ctrl[self._finger_act2_id] = self.FINGER_CLOSE_POS

    # ------------------------------------------------------------------
    # Rope interaction
    # ------------------------------------------------------------------

    def _get_body_pos(self, body_name: str) -> np.ndarray:
        """Get the world-frame position of a body by name.

        Parameters
        ----------
        body_name : str
            Name of the body in the MuJoCo model.

        Returns
        -------
        np.ndarray, shape (3,)
            World-frame position of the body.
        """
        body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, body_name
        )
        if body_id < 0:
            raise ValueError(f"Body '{body_name}' not found in model")
        return self.data.xpos[body_id].copy()

    def _get_gripper_pos(self) -> np.ndarray:
        """Get the midpoint between the two finger tips.

        Uses the finger_left_site and finger_right_site to compute the
        center of the gripper.

        Returns
        -------
        np.ndarray, shape (3,)
            World-frame position of the gripper center.
        """
        try:
            left_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "finger_left_site"
            )
            right_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "finger_right_site"
            )
            left_pos = self.data.site_xpos[left_id]
            right_pos = self.data.site_xpos[right_id]
            return (left_pos + right_pos) / 2.0
        except Exception:
            # Fallback: use the hand body
            return self._get_body_pos("fr3_hand")

    def get_rope_grasp_point(self, segment_idx: int = 20) -> np.ndarray:
        """Get the world position of a rope segment.

        Parameters
        ----------
        segment_idx : int
            Index of the rope segment (0-39).

        Returns
        -------
        np.ndarray, shape (3,)
            World-frame position of the rope segment.
        """
        body_name = f"seg{segment_idx}"
        return self._get_body_pos(body_name)

    def check_grasp_success(self, segment_idx: int = 20) -> bool:
        """Check if the rope is currently grasped by the gripper.

        A grasp is considered successful when the gripper is closed and
        a rope segment is close to the gripper center.

        Parameters
        ----------
        segment_idx : int
            Index of the rope segment to check (default 20).

        Returns
        -------
        bool
            True if the rope appears to be grasped.
        """
        # Check that gripper is in closed position
        act1_val = self.data.ctrl[self._finger_act1_id]
        act2_val = self.data.ctrl[self._finger_act2_id]
        if act1_val > 0.01 or act2_val > 0.01:
            return False

        # Check distance between gripper and rope segment
        gripper_pos = self._get_gripper_pos()
        rope_pos = self.get_rope_grasp_point(segment_idx)
        distance = np.linalg.norm(gripper_pos - rope_pos)
        return distance < self.GRASP_DISTANCE_THRESHOLD

    # ------------------------------------------------------------------
    # Constraint management
    # ------------------------------------------------------------------

    def create_grasp_constraint(self, segment_idx: int):
        """Create a virtual grasp constraint between the gripper and a rope segment.

        Records the current offset between the gripper center and the rope
        segment so that update_grasp can apply corrective forces.

        Parameters
        ----------
        segment_idx : int
            Index of the rope segment to grasp (0-39).
        """
        self._grasp_segment_idx = segment_idx

        # Record the offset: rope_pos - gripper_pos at the moment of grasp
        gripper_pos = self._get_gripper_pos()
        rope_pos = self.get_rope_grasp_point(segment_idx)
        self._grasp_offset = rope_pos - gripper_pos

        self.is_grasped = True

    def remove_grasp_constraint(self):
        """Remove the current grasp constraint."""
        self.is_grasped = False
        self._grasp_segment_idx = None
        self._grasp_offset = None

    def update_grasp(self):
        """Update the grasp state each simulation step.

        When grasped, directly moves the rope_base to follow the gripper
        by modifying the freejoint qpos. This is more reliable than
        applying forces for lifting the rope.
        """
        if not self.is_grasped:
            return

        if self._grasp_segment_idx is None:
            return

        # Get current gripper position
        gripper_pos = self._get_gripper_pos()

        # Where the rope segment should be
        expected_rope_pos = gripper_pos + self._grasp_offset

        # Get current rope segment position
        rope_pos = self.get_rope_grasp_point(self._grasp_segment_idx)

        # Compute the offset needed to move rope to expected position
        delta = expected_rope_pos - rope_pos

        # Get rope_base freejoint qpos address
        rope_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, 'rope_free'
        )
        if rope_joint_id < 0:
            return

        rope_qpos_addr = self.model.jnt_qposadr[rope_joint_id]

        # Directly move the rope_base by the delta
        self.data.qpos[rope_qpos_addr] += delta[0]
        self.data.qpos[rope_qpos_addr + 1] += delta[1]
        self.data.qpos[rope_qpos_addr + 2] += delta[2]
