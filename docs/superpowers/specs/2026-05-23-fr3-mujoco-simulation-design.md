# FR3 MuJoCo Simulation Script Design

## Overview

Create a Python script `simulate_fr3.py` in `franka_fr3_v2/` that loads the existing MJCF model of the Franka Research 3 robot, opens an interactive 3D viewer, and provides keyboard-based joint position control.

## Requirements

- Load the FR3 MJCF model (`scene.xml`) into MuJoCo
- Launch an interactive 3D viewer window for visualization
- Control all 7 joints via keyboard (select joint, adjust target angle)
- Print joint state information to the terminal
- Enforce joint limits from the MJCF model
- Reset to home keyframe on demand

## Architecture

Single Python script: `franka_fr3_v2/simulate_fr3.py`.

### Dependencies

- `mujoco` (Python package) - physics simulation and viewer
- `threading` (stdlib) - keyboard input thread
- `msvcrt` (Windows stdlib) - non-blocking single-character input

### Model Loading

```python
model = mujoco.MjModel.from_xml_path('scene.xml')
data = mujoco.MjData(model)
```

- Load `scene.xml` which includes `fr3v2.xml` and adds ground plane, skybox, lighting
- Create `MjData` instance for simulation state
- Load home keyframe: `mujoco.mj_resetDataKeyframe(model, data, 0)`

### Viewer

- `mujoco.viewer.launch_passive(model, data)` for interactive 3D window
- Set initial camera: free camera, looking at robot center, distance ~2.0m

### Joint Control

The FR3 has 7 joints, each with a position actuator:

| Joint | Actuator | Range (rad) | Force Limit |
|-------|----------|-------------|-------------|
| fr3v2_joint1 | fr3v2_joint1 | [-2.7437, 2.7437] | 87 Nm |
| fr3v2_joint2 | fr3v2_joint2 | [-1.7837, 1.7837] | 87 Nm |
| fr3v2_joint3 | fr3v2_joint3 | [-2.9007, 2.9007] | 87 Nm |
| fr3v2_joint4 | fr3v2_joint4 | [-3.0421, -0.1518] | 87 Nm |
| fr3v2_joint5 | fr3v2_joint5 | [-2.8065, 2.8065] | 12 Nm |
| fr3v2_joint6 | fr3v2_joint6 | [0.5445, 4.5169] | 12 Nm |
| fr3v2_joint7 | fr3v2_joint7 | [-3.0159, 3.0159] | 12 Nm |

Control via `data.ctrl[i]` sets the target position for joint `i+1`. MuJoCo's built-in PD controller (kp/kv defined in MJCF) drives joints to targets.

### Keyboard Interaction

Use a separate thread reading from stdin for keyboard input. The main thread runs the simulation loop; a daemon thread listens for keypresses and updates shared state.

```
1-7     : Select joint to control
+/-     : Increase/decrease target angle (step: 0.05 rad)
r       : Reset to home keyframe
q       : Quit
```

### Simulation Loop

```python
while viewer.is_running():
    1. Check shared state for keyboard commands
    2. Update data.ctrl[selected_joint] with clamped target
    3. mujoco.mj_step(model, data)
    4. viewer.sync()
```

### Joint State Display

Each step prints to terminal:
```
Joint 1: actual=0.000  target=0.000 | Joint 2: actual=0.000  target=0.000 | ...
```

### Joint Limit Enforcement

Read joint ranges from `model.jnt_range` at startup. Clamp target angles to stay within limits.

## File Structure

```
franka_fr3_v2/
  simulate_fr3.py     <-- NEW: simulation script
  scene.xml           <-- existing: scene wrapper
  fr3v2.xml           <-- existing: robot model
  assets/             <-- existing: mesh files
```

## Error Handling

- If `scene.xml` not found: print clear error with expected path
- If `mujoco` not installed: print installation instructions (`pip install mujoco`)

## Testing

Run: `python simulate_fr3.py` from the `franka_fr3_v2/` directory.

Expected behavior:
1. MuJoCo viewer window opens showing the FR3 robot in home pose
2. Terminal prints keyboard instructions and joint state
3. Pressing 1-7 selects a joint, +/- adjusts its angle
4. Robot moves smoothly to target positions
5. `r` resets to home, `q` quits
