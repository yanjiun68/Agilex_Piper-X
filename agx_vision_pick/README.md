# AGX Vision Pick

An independent, no-AprilTag, no-lifting grasp package. It does not modify the AGX driver,
MoveIt configuration, or the Kubuntu reference package.

This workspace is intentionally pruned for the Piper arm with the AGX gripper; other
AGX arm and Revo2 model assets are not included.

## Launch layers

1. `step1_robot.launch.py`: AGX driver, ros2_control, MoveIt and RViz.
2. `step2_perception.launch.py`: official RealSense launch plus `best_4.pt` handle detector,
   aligned-depth projection, stability filter and camera-to-base TF transformation.
3. `step3_grasp.launch.py`: action-controlled MoveIt/gripper state machine.
4. `all_in_one.launch.py`: includes all three layers (it does not auto-start motion).

The verified handle model is installed from `models/best_4.pt`; runtime perception
does not depend on the Kubuntu example workspace.

## Required checks before motion

Step 3 rejects `/agx_pick/start` unless:

- Step 1 has reported that its automatic ready motion finished
- complete real joint feedback is present
- MoveIt, gripper and Cartesian execution interfaces are available
- the camera extrinsics and TCP offset are marked configured
- a fresh, stable and locked target exists in `base_link`
- the target and planned destinations remain inside the configured workspace bounds

Detected-object bounds and TCP motion bounds are configured separately. This prevents
the eye-in-hand target filter from incorrectly rejecting the lower endpoint of the
tested Cartesian approach.

Use the `/agx_pick/check_ready` Action to see any blocker before starting `/agx_pick/start`.

The current measured Piper TCP is centered on the flange axis, 85 mm forward:
`[x, y, z, roll, pitch, yaw] = [0, 0, 0.085, 0, 0, 0]` in `link6`.

## 快速启动

进入工作空间并加载 ROS 环境：

```bash
# Run from the ROS 2 workspace root.
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch agx_vision_pick all_in_one.launch.py
```

`all_in_one.launch.py` 的启动顺序：

1. 0 秒：Step 1 启动 CAN、AGX 驱动、ros2_control、MoveIt 和 RViz，并自动移动到 `ready`。
2. 12 秒：Step 2 启动 RealSense、相机 TF、提手检测和 detection 画面。
3. 25 秒：Step 3 启动抓取协调器并保持 `IDLE`，等待 Action goal。

`all_in_one` 不会自动开始抓取。停止全部节点时，在 launch 终端按 `Ctrl+C`。

## 分步启动（排错用）

不要在 `all_in_one` 已经运行时再执行下面命令，否则会产生重复的
AGX 驱动、MoveIt、RealSense 或抓取协调节点。每个终端都先加载同一个工作空间：

```bash
# Run from the ROS 2 workspace root.
source /opt/ros/humble/setup.bash
source install/setup.bash
```

### Step 1：机械臂、MoveIt 和 ready

```bash
ros2 launch agx_vision_pick step1_robot.launch.py
```

Step 1 默认自动配置 `can0` 为 1 Mbit/s，并在全部反馈和控制器就绪后等待
2 秒再移动到 `ready`。如果只需要诊断且不允许自动移动：

```bash
ros2 launch agx_vision_pick step1_robot.launch.py move_to_ready:=false
```

非默认 CAN 接口的例子：

```bash
ros2 launch agx_vision_pick step1_robot.launch.py can_port:=can0 can_bitrate:=1000000
```

### Step 2：RealSense、目标检测和 detection 画面

另开一个终端：

```bash
# Run from the ROS 2 workspace root.
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch agx_vision_pick step2_perception.launch.py
```

默认会打开 `/agx_pick/debug_image` 的 detection 画面。如果不需要 GUI：

```bash
ros2 launch agx_vision_pick step2_perception.launch.py show_detection_view:=false
```

### Step 3：抓取协调器

确认 Step 1 和 Step 2 正常后，再另开一个终端：

```bash
# Run from the ROS 2 workspace root.
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch agx_vision_pick step3_grasp.launch.py
```

Step 3 启动后保持 `IDLE`，不会自动抓取。先调用 `/agx_pick/check_ready`，
只在返回 `READY` 后才单次调用 `/agx_pick/start`。

## 安全关闭和残留检查

在每个 launch 终端按 `Ctrl+C`。等待关闭完成后检查：

```bash
ros2 node list
ps -ef | grep -E 'agx_arm_ctrl|move_group|realsense2_camera|object_pose_node|pick_coordinator' | grep -v grep
```

`Ctrl+C` 关闭 MoveIt/RViz 时可能出现 shutdown traceback 或 segmentation fault 日志；
如果上述进程检查为空，它们是关闭阶段日志，不表示节点仍在运行。

## Piper leader/follower 反馈恢复

正常抓取需要 Piper 处于 follower/slave 模式。如果 CAN 有 `0x3A*` 帧、没有
`0x2A*` 帧，且 `/feedback/joint_states` 没有数据，先停止所有 ROS 节点，再执行：

```bash
python3 - <<'PY'
import time
from pyAgxArm import create_agx_arm_config, AgxArmFactory, PiperFW

config = create_agx_arm_config(
    robot='piper', comm='can', channel='can0',
    firmeware_version=PiperFW.V188)
robot = AgxArmFactory.create_arm(config)
robot.connect()
time.sleep(0.5)
robot.set_follower_mode()
time.sleep(1.0)
robot.disconnect()
print('Piper follower/slave mode restored')
PY
```

这是 AgileX SDK 公开的 follower 模式切换，等价于
`MasterSlaveConfig(0xFC, 0, 0, 0)`。它不发送位置轨迹。不要在 Step 1 或
all-in-one 运行时执行。

## Action 调用

在新的终端先加载环境：

```bash
# Run from the ROS 2 workspace root.
source /opt/ros/humble/setup.bash
source install/setup.bash
```

### 1. 先到对应高度的检测位

每次抓取前必须先完成一个检测位 Action。当前 low、medium 和 high 均已配置。

```bash
# Low：已配置，角度 [0, 138, -55, -1, -44, 2]°
ros2 action send_goal /agx_pick/detect_low agx_arm_msgs/action/Trigger '{}'

# Medium：已配置，角度 [1, 16, -6, 0, 4, 1]°
ros2 action send_goal /agx_pick/detect_medium agx_arm_msgs/action/Trigger '{}'

# High：已配置，角度 [0, 77, -97, -1, 36, 2]°
ros2 action send_goal /agx_pick/detect_high agx_arm_msgs/action/Trigger '{}'
```

等待 `/agx_pick/state` 出现 `DETECT_LOW_READY`（或 medium/high 对应状态）后，
让相机在该姿势重新检测并锁定目标。

### 2. 检查是否可以抓取

```bash
ros2 action send_goal /agx_pick/check_ready agx_arm_msgs/action/Trigger '{}'
```

只有返回以下结果才调用 `/start`：

```text
success=True
message='READY'
```

### 3. 执行一次完整抓取

每次只调用一次：

```bash
ros2 action send_goal /agx_pick/start agx_arm_msgs/action/Trigger '{}'
```

固定动作顺序：

```text
锁定目标
→ 10 cm pregrasp
→ 固定偏移 [-0.004, -0.080, -0.073] m
→ 打开夹爪
→ 6 cm Cartesian approach
→ 闭合夹爪
→ 保持闭合移动到释放位置 [1, 16, -6, 0, 4, 1]°
→ HOLDING_RELEASE_READY
```

Action 结果返回 `success=True` 才表示完整抓取流程已完成；最终状态应为
`HOLDING_RELEASE_READY`。

### 4. 打开夹爪、释放并回 Home

仅在 `HOLDING_RELEASE_READY` 时允许使用，防止在非释放位置意外松开物体。它会
打开夹爪，然后 MoveIt 回到全零 Home `[0, 0, 0, 0, 0, 0]`：

```bash
ros2 action send_goal /agx_pick/release agx_arm_msgs/action/Trigger '{}'
```

### 5. 取消当前动作

```bash
ros2 action cancel /agx_pick/start
```

标准 Action 取消会请求取消当前抓取流程。紧急情况下应优先使用机械臂实体急停。

### 6. 错误后复位并返回 ready

只在机械臂没有持物且没有运动时使用：

```bash
ros2 action send_goal /agx_pick/reset agx_arm_msgs/action/Trigger '{}'
```

若状态为 `HOLDING_RELEASE_READY`，应先使用 `/agx_pick/release`，不能直接 reset。

## 常用状态检查

```bash
# Step 3 状态
ros2 topic echo /agx_pick/state

# 感知状态、锁定状态和目标 Pose
ros2 topic echo /agx_pick/perception_status
ros2 topic echo /agx_pick/target_locked
ros2 topic echo /agx_pick/target_pose

# 机械臂与夹爪反馈
ros2 topic echo /feedback/arm_status --once
ros2 topic echo /feedback/gripper_status --once
ros2 topic echo /feedback/joint_states --once

# ros2_control 控制器
ros2 control list_controllers
```

正常情况下，下列控制器应全部为 `active`：

```text
arm_controller
gripper_controller
joint_state_broadcaster
```

`start` freezes one fresh stable/locked target in `base_link`, applies the configured
grasp offset, moves to pregrasp, opens the gripper, executes a collision-checked
Cartesian approach, closes the gripper, and keeps it closed while moving to the
configured release-wait state. It finishes in `HOLDING_RELEASE_READY`.
The separate `release` Action opens the gripper only after that state is reached,
then returns the arm to all-zero Home.

Step 1 publishes a transient `/agx_pick/ready_state_reached` handshake after its automatic
ready motion finishes. Step 3 requires it by default so both nodes cannot command MoveIt
at the same time. If Step 1 is intentionally launched with `move_to_ready:=false`, also set
`require_startup_ready: false` in the Step 3 configuration before using its start service.
