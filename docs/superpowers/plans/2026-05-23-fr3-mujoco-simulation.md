# FR3 MuJoCo Simulation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create a Python script that loads the Franka FR3 MJCF model into MuJoCo, opens an interactive 3D viewer, and provides keyboard-based joint position control.

**Architecture:** Single script `simulate_fr3.py` that loads `scene.xml`, launches the MuJoCo passive viewer, and uses a daemon thread for keyboard input to control 7 joint actuators via `data.ctrl`.

**Tech Stack:** Python 3, `mujoco` package, `threading` (stdlib), `msvcrt` (Windows stdlib)

---

## File Structure

```
franka_fr3_v2/
  simulate_fr3.py     <-- NEW: the only file we create
  scene.xml           <-- existing, not modified
  fr3v2.xml           <-- existing, not modified
  assets/             <-- existing, not modified
```

---

### Task 1: Basic Model Loading and Viewer

**Files:**
- Create: `franka_fr3_v2/simulate_fr3.py`

- [ ] **Step 1: Create script with model loading and viewer**

```python
"""FR3 MuJoCo simulation - load model and launch interactive viewer."""

import mujoco
import mujoco.viewer
import numpy as np
import sys
import os


def main():
    # Load model
    xml_path = os.path.join(os.path.dirname(__file__), "scene.xml")
    if not os.path.exists(xml_path):
        print(f"Error: Model file not found: {xml_path}")
        sys.exit(1)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # Reset to home keyframe
    mujoco.mj_resetDataKeyframe(model, data, 0)

    # Print model info
    print(f"Model loaded: {model.nq} DoF, {model.nu} actuators")
    print(f"Joint names: {[model.joint(i).name for i in range(model.njnt)]}")

    # Launch viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Set camera
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, 0.0, 0.4]
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30

        print("\nViewer opened. Close the window to exit.")
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()

    print("Viewer closed. Exiting.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run and verify model loads and viewer opens**

Run: `cd e:/Mujoco_Simulink/Franka/franka_fr3_v2 && python simulate_fr3.py`

Expected output in terminal:
```
Model loaded: 7 DoF, 7 actuators
Joint names: ['fr3v2_joint1', 'fr3v2_joint2', ...]

Viewer opened. Close the window to exit.
```

Expected: MuJoCo viewer window opens showing the FR3 robot in home pose. Robot stays stationary (home keyframe). Close window to exit.

- [ ] **Step 3: Commit**

```bash
git add simulate_fr3.py
git commit -m "feat: add FR3 MuJoCo model loading and viewer script"
```

---

### Task 2: Keyboard Input Thread

**Files:**
- Modify: `franka_fr3_v2/simulate_fr3.py`

- [ ] **Step 1: Add keyboard input thread**

Add after the imports:

```python
import threading


def keyboard_listener(command_queue, stop_event):
    """Daemon thread that reads single keypresses from stdin."""
    import msvcrt
    print("\nKeyboard controls:")
    print("  1-7     : Select joint to control")
    print("  +/-     : Increase/decrease target angle (step: 0.05 rad)")
    print("  r       : Reset to home keyframe")
    print("  q       : Quit")
    print()

    while not stop_event.is_set():
        if msvcrt.kbhit():
            key = msvcrt.getch().decode("utf-8", errors="ignore")
            command_queue.put(key)
```

- [ ] **Step 2: Integrate keyboard thread into main loop**

Replace the `main()` function:

```python
def main():
    import queue

    xml_path = os.path.join(os.path.dirname(__file__), "scene.xml")
    if not os.path.exists(xml_path):
        print(f"Error: Model file not found: {xml_path}")
        sys.exit(1)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    print(f"Model loaded: {model.nq} DoF, {model.nu} actuators")

    # Shared state
    command_queue = queue.Queue()
    stop_event = threading.Event()

    # Start keyboard listener thread
    kb_thread = threading.Thread(
        target=keyboard_listener,
        args=(command_queue, stop_event),
        daemon=True,
    )
    kb_thread.start()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, 0.0, 0.4]
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30

        while viewer.is_running():
            # Drain command queue
            while not command_queue.empty():
                key = command_queue.get_nowait()
                if key == "q":
                    stop_event.set()
                    viewer.close()
                    return

            mujoco.mj_step(model, data)
            viewer.sync()

    stop_event.set()
    print("Exiting.")
```

- [ ] **Step 3: Run and verify keyboard input works**

Run: `cd e:/Mujoco_Simulink/Franka/franka_fr3_v2 && python simulate_fr3.py`

Expected: Terminal prints keyboard controls. Pressing `q` exits the program. Pressing other keys does nothing yet (no joint control implemented).

- [ ] **Step 4: Commit**

```bash
git add simulate_fr3.py
git commit -m "feat: add keyboard input thread for joint control"
```

---

### Task 3: Joint Selection and Target Angle Control

**Files:**
- Modify: `franka_fr3_v2/simulate_fr3.py`

- [ ] **Step 1: Add joint control state and logic**

Add after `keyboard_listener` function:

```python
STEP_SIZE = 0.05  # radians per keypress


class JointController:
    def __init__(self, model):
        self.model = model
        self.selected_joint = 0  # index 0-6
        self.joint_ranges = model.jnt_range  # shape (njnt, 2)
        self.num_joints = model.njnt

    def select_joint(self, index):
        if 0 <= index < self.num_joints:
            self.selected_joint = index
            name = self.model.joint(index).name
            print(f"Selected joint {index + 1}: {name}")

    def adjust_target(self, data, delta):
        idx = self.selected_joint
        current = data.ctrl[idx]
        lo, hi = self.joint_ranges[idx]
        new_target = np.clip(current + delta, lo, hi)
        data.ctrl[idx] = new_target

    def reset_to_home(self, data):
        mujoco.mj_resetDataKeyframe(self.model, data, 0)
        print("Reset to home keyframe")
```

- [ ] **Step 2: Integrate JointController into main loop**

Replace the main loop body:

```python
    controller = JointController(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, 0.0, 0.4]
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30

        while viewer.is_running():
            while not command_queue.empty():
                key = command_queue.get_nowait()
                if key == "q":
                    stop_event.set()
                    viewer.close()
                    return
                elif key in "1234567":
                    controller.select_joint(int(key) - 1)
                elif key in ("+", "="):
                    controller.adjust_target(data, STEP_SIZE)
                elif key in ("-", "_"):
                    controller.adjust_target(data, -STEP_SIZE)
                elif key == "r":
                    controller.reset_to_home(data)

            mujoco.mj_step(model, data)
            viewer.sync()
```

- [ ] **Step 3: Run and verify joint control**

Run: `cd e:/Mujoco_Simulink/Franka/franka_fr3_v2 && python simulate_fr3.py`

Expected behavior:
1. Press `1` → terminal prints "Selected joint 1: fr3v2_joint1"
2. Press `+` multiple times → joint 1 moves
3. Press `2`, then `-` → joint 2 moves in opposite direction
4. Press `r` → robot returns to home pose
5. Press `q` → exits

- [ ] **Step 4: Commit**

```bash
git add simulate_fr3.py
git commit -m "feat: add joint selection and position control"
```

---

### Task 4: Joint State Display

**Files:**
- Modify: `franka_fr3_v2/simulate_fr3.py`

- [ ] **Step 1: Add joint state printing**

Add after `JointController`:

```python
def print_joint_state(model, data, controller):
    """Print current joint positions and targets."""
    parts = []
    for i in range(model.njnt):
        actual = data.qpos[i]
        target = data.ctrl[i]
        marker = " *" if i == controller.selected_joint else ""
        parts.append(f"J{i+1}:{actual:+.3f}/{target:+.3f}{marker}")
    print("\r" + " | ".join(parts), end="", flush=True)
```

- [ ] **Step 2: Call print_joint_state in the loop**

Add inside the `while viewer.is_running():` loop, after `viewer.sync()`:

```python
            print_joint_state(model, data, controller)
```

- [ ] **Step 3: Run and verify display**

Run: `cd e:/Mujoco_Simulink/Franka/franka_fr3_v2 && python simulate_fr3.py`

Expected: Terminal continuously updates with joint state line like:
```
J1:+0.000/+0.000 | J2:+0.000/+0.000 | J3:+0.000/+0.000 | J4:-1.571/-1.571 | J5:+0.000/+0.000 | J6:+1.571/+1.571 | J7:-0.785/-0.785 *
```
The `*` marks the selected joint. After pressing `+`, the target value changes and the robot starts moving.

- [ ] **Step 4: Commit**

```bash
git add simulate_fr3.py
git commit -m "feat: add joint state display"
```

---

### Task 5: Error Handling and Final Polish

**Files:**
- Modify: `franka_fr3_v2/simulate_fr3.py`

- [ ] **Step 1: Add import error handling**

Replace the imports section:

```python
"""FR3 MuJoCo simulation - load model and launch interactive viewer."""

import sys
import os
import threading
import queue

try:
    import mujoco
    import mujoco.viewer
except ImportError:
    print("Error: mujoco package not found.")
    print("Install it with: pip install mujoco")
    sys.exit(1)

import numpy as np

if sys.platform == "win32":
    import msvcrt
else:
    print("Warning: This script uses msvcrt for keyboard input (Windows only).")
    print("On Linux/Mac, replace with select-based input.")
    sys.exit(1)
```

- [ ] **Step 2: Add final newlines to print_joint_state output**

Update `print_joint_state` to print a newline on exit so the terminal isn't garbled:

In the main loop, add before `stop_event.set()` after the `q` key handler:

```python
                    print()  # newline after joint state display
```

- [ ] **Step 3: Final end-to-end test**

Run: `cd e:/Mujoco_Simulink/Franka/franka_fr3_v2 && python simulate_fr3.py`

Full test sequence:
1. Script starts, prints model info and keyboard controls
2. Viewer opens showing FR3 in home pose
3. Press `1`, then `+` five times → joint 1 moves, display updates
4. Press `3`, then `-` three times → joint 3 moves
5. Press `r` → robot resets to home
6. Press `q` → script exits cleanly

- [ ] **Step 4: Commit**

```bash
git add simulate_fr3.py
git commit -m "feat: add error handling and final polish"
```

---

## Verification Checklist

After all tasks, verify:
- [ ] `python simulate_fr3.py` runs without errors
- [ ] MuJoCo viewer shows the FR3 robot
- [ ] All 7 joints are controllable via keyboard
- [ ] Joint limits are enforced (can't go past min/max)
- [ ] `r` resets to home pose
- [ ] `q` exits cleanly
- [ ] Joint state is displayed in terminal
