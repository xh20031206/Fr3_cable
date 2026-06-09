"""Tests for GraspController using TDD approach."""

import numpy as np
import mujoco
import pytest
import os
import sys

# Add parent directory to path so we can import grasp_controller
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from grasp_controller import GraspController


@pytest.fixture
def model_and_data():
    """Load the FR3 scene and return (model, data)."""
    xml_path = os.path.join(os.path.dirname(__file__), "..", "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    # Reset to home keyframe
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.fixture
def grasp_controller(model_and_data):
    """Create a GraspController instance."""
    model, data = model_and_data
    return GraspController(model, data)


def test_grasp_controller_init(grasp_controller):
    """Verify GraspController can be created."""
    assert grasp_controller is not None
    assert grasp_controller.model is not None
    assert grasp_controller.data is not None


def test_gripper_open(grasp_controller):
    """Verify gripper opens (finger position = 0.04)."""
    grasp_controller.open_gripper()
    data = grasp_controller.data

    # Get actuator IDs
    act1_id = mujoco.mj_name2id(
        grasp_controller.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_actuator1"
    )
    act2_id = mujoco.mj_name2id(
        grasp_controller.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_actuator2"
    )

    # After open, actuator controls should be 0.04
    assert data.ctrl[act1_id] == pytest.approx(0.04, abs=1e-6), (
        f"finger_actuator1 ctrl={data.ctrl[act1_id]}, expected 0.04"
    )
    assert data.ctrl[act2_id] == pytest.approx(0.04, abs=1e-6), (
        f"finger_actuator2 ctrl={data.ctrl[act2_id]}, expected 0.04"
    )


def test_gripper_close(grasp_controller):
    """Verify gripper closes (finger position = 0.0)."""
    # First open, then close
    grasp_controller.open_gripper()
    grasp_controller.close_gripper()
    data = grasp_controller.data

    act1_id = mujoco.mj_name2id(
        grasp_controller.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_actuator1"
    )
    act2_id = mujoco.mj_name2id(
        grasp_controller.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_actuator2"
    )

    # After close, actuator controls should be 0.0
    assert data.ctrl[act1_id] == pytest.approx(0.0, abs=1e-6), (
        f"finger_actuator1 ctrl={data.ctrl[act1_id]}, expected 0.0"
    )
    assert data.ctrl[act2_id] == pytest.approx(0.0, abs=1e-6), (
        f"finger_actuator2 ctrl={data.ctrl[act2_id]}, expected 0.0"
    )


def test_get_rope_grasp_point(grasp_controller):
    """Verify can get rope grasp point position."""
    pos = grasp_controller.get_rope_grasp_point(segment_idx=20)

    # Should return a 3D numpy array
    assert isinstance(pos, np.ndarray)
    assert pos.shape == (3,)
    assert np.isfinite(pos).all()

    # The rope segments are nested, so seg20 has a cumulative x offset
    # from rope_base. The position should be finite and non-trivial.
    # With 20 segments of 0.005m each, x should be around 0.1 (relative to rope_base)
    assert pos[0] > 0.0, (
        f"Rope grasp point x={pos[0]:.4f}, expected positive"
    )


def test_check_grasp_success(grasp_controller):
    """Verify grasp detection works."""
    # Before any grasping, check_grasp_success should return False
    result = grasp_controller.check_grasp_success()
    assert not result  # Should be False (or np.False_)


def test_grasp_controller_init_actuator_ids(grasp_controller):
    """Verify that actuator IDs are resolved during init."""
    assert grasp_controller._finger_act1_id >= 0
    assert grasp_controller._finger_act2_id >= 0


def test_grasp_controller_init_rope_body_ids(grasp_controller):
    """Verify that rope segment body IDs can be resolved."""
    model = grasp_controller.model
    # seg20 should exist in the model
    seg20_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "seg20")
    assert seg20_id >= 0, "seg20 body not found in model"


def test_get_rope_grasp_point_different_segments(grasp_controller):
    """Verify grasp point works for different segments."""
    pos_0 = grasp_controller.get_rope_grasp_point(segment_idx=0)
    pos_20 = grasp_controller.get_rope_grasp_point(segment_idx=20)
    pos_39 = grasp_controller.get_rope_grasp_point(segment_idx=39)

    # All should be valid 3D positions
    for pos in [pos_0, pos_20, pos_39]:
        assert isinstance(pos, np.ndarray)
        assert pos.shape == (3,)
        assert np.isfinite(pos).all()

    # They should be different positions (rope has length)
    assert not np.allclose(pos_0, pos_20), "seg0 and seg20 should have different positions"
    assert not np.allclose(pos_20, pos_39), "seg20 and seg39 should have different positions"


def test_create_grasp_constraint(grasp_controller):
    """Verify grasp constraint can be created."""
    grasp_controller.create_grasp_constraint(segment_idx=20)
    assert grasp_controller.is_grasped is True


def test_remove_grasp_constraint(grasp_controller):
    """Verify grasp constraint can be removed."""
    grasp_controller.create_grasp_constraint(segment_idx=20)
    grasp_controller.remove_grasp_constraint()
    assert grasp_controller.is_grasped is False


def test_create_and_remove_grasp_constraint_cycle(grasp_controller):
    """Verify multiple create/remove cycles work."""
    for seg_idx in [10, 20, 30]:
        grasp_controller.create_grasp_constraint(segment_idx=seg_idx)
        assert grasp_controller.is_grasped is True
        grasp_controller.remove_grasp_constraint()
        assert grasp_controller.is_grasped is False


def test_update_grasp(grasp_controller):
    """Verify update_grasp runs without error when not grasping."""
    # Should not raise when not in a grasped state
    grasp_controller.update_grasp()


def test_update_grasp_when_grasping(grasp_controller):
    """Verify update_grasp maintains grasp when grasping."""
    grasp_controller.create_grasp_constraint(segment_idx=20)
    # Run a few update steps
    for _ in range(10):
        grasp_controller.update_grasp()
    assert grasp_controller.is_grasped is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
