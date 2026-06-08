# Changelog – Franka Robotics FR3 Clamp Jaw

All notable changes to this model will be documented in this file.

## [2026-06-08]

### Changed

- **Gripper driver**: Replaced tendon-based `general` actuator with two independent `position` actuators (`kp=100, kv=10`) for symmetric finger control
- **Contact**: Added soft contact parameters (`solref`, `solimp`) to finger collision geoms; added `<exclude>` for finger-finger contact
- **Simulation script**: Updated `simulate_fr3.py` with dual-actuator control (`ctrl[7]`, `ctrl[8]`), finger distance measurement, and green sphere visualization sites

### Removed

- Tendon mechanism (`split` tendon with `coef=0.5`) — caused asymmetric finger movement
- Equality constraint (`joint` equality) — redundant with tendon, caused solver conflicts
- Development planning docs (`docs/superpowers/`)

### Added

- `.gitignore` for Python/IDE/OS artifacts
- Green sphere `<site>` elements on both fingertips for distance visualization
- Real-time finger distance and joint position printing in simulation

## [2025-07-21]

- Added the fr3_v2 meshes, xml, etc.
