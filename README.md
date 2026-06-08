# FR3 Clamp Jaw — MuJoCo 仿真

基于 MuJoCo 的 Franka Research 3 (FR3) 机器人夹爪仿真项目。包含完整的 FR3 臂 + Franka Hand 并指夹爪模型，支持交互式仿真和夹爪开合控制。

<p float="left">
  <img src="fr3v2.png" width="400">
</p>

## 环境要求

- Python 3.8+
- MuJoCo 3.1.3+
- Windows（使用 `msvcrt` 进行键盘输入）

## 安装

```bash
pip install mujoco numpy
```

## 使用

```bash
python simulate_fr3.py
```

### 控制方式

| 按键 | 功能 |
|------|------|
| `g` | 切换夹爪开/合 |
| `q` | 退出 |

仿真启动后，终端会实时打印夹爪两指之间的距离和关节位置。

## 项目结构

```
├── fr3v2.xml          # FR3 机器人 + Franka Hand MJCF 模型
├── scene.xml          # 仿真场景（地面、光照、天空盒）
├── simulate_fr3.py    # 仿真控制脚本
├── assets/            # 网格文件（OBJ/STL）
├── fr3v2.png          # 模型预览图
├── LICENSE            # Apache-2.0
└── CHANGELOG.md
```

## 夹爪设计

Franka Hand 并指夹爪的关键配置：

- **关节类型**：两个滑动关节（`finger_joint1`、`finger_joint2`），沿 Y 轴，行程 0~4cm
- **驱动方式**：两个独立 position 驱动器，对称控制（`ctrl[7]`、`ctrl[8]` 设相同目标值）
- **同步保证**：物理层面天然对称 — 两指从同一位置出发，相同目标值 → 同步运动

### 驱动器参数

| 参数 | 值 | 说明 |
|------|-----|------|
| kp | 100 | 位置增益 |
| kv | 10 | 速度增益 |
| 关节范围 | [0, 0.04] m | 滑动行程 |

### 接触配置

- 手掌与手指之间排除接触（避免自碰撞干扰）
- 手指碰撞体保留软接触参数（`solref="0.01 1"`），可用于抓取物体

## 模型来源

基于 [Franka Robotics](https://franka.de) 官方 URDF 描述转换而来，参考 [franka_description](https://github.com/frankaemika/franka_description) v1.0.1。

## License

[Apache-2.0](LICENSE)
