## 快速启动

进入工作空间并加载 ROS 环境：

```bash
# 从 ROS 2 工作空间根目录运行。
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch agx_vision_pick all_in_one.launch.py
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
### 2. 检查是否可以抓取 (可有可无)

```bash
ros2 action send_goal /agx_pick/check_ready agx_arm_msgs/action/Trigger '{}'
```
### 3. 执行一次完整抓取

每次只调用一次：

```bash
ros2 action send_goal /agx_pick/start agx_arm_msgs/action/Trigger '{}'
```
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
### 6. 错误后复位并返回 ready

只在机械臂没有持物且没有运动时使用：

```bash
ros2 action send_goal /agx_pick/reset agx_arm_msgs/action/Trigger '{}'
```

三个核心节点
object_pose_node.py
[object_pose_node.py](agx_vision_pick/object_pose_node.py) 是视觉与目标定位节点。
它做的事情：
1. 接收彩色图、已对齐深度图和相机内参。
2. 以 10 Hz 对 RGB 运行 best_4.pt YOLO 模型。
3. 只接受类别名为 paper bag handle 的检测框。
4. 排除贴边框、面积过小的检测框。
5. 取检测框内偏上位置作为提手抓取点，并在周围深度窗口取中位数。
6. 由针孔相机模型把像素 (u, v, depth) 反投影成相机三维点。
7. 使用 TF 将点从相机坐标变换到 base_link。
8. 通过连续样本稳定性、3 秒锁定时间和位置容差过滤抖动。
9. 发布冻结目标 TF frozen_grasp_target、目标 Pose、稳定/锁定布尔值和标注调试图。
主要 ROS 接口：
- 输入：/camera/camera/color/image_raw
- 输入：/camera/camera/aligned_depth_to_color/image_raw
- 输入：/camera/camera/color/camera_info
- 输出：/agx_pick/target_pose
- 输出：/agx_pick/target_stable
- 输出：/agx_pick/target_locked
- 输出：/agx_pick/perception_status
- 输出：/agx_pick/debug_image
ready_state_node.py
[ready_state_node.py](agx_vision_pick/ready_state_node.py) 只在启动时运行一次。
它先等待：
- 六个机械臂关节和夹爪的真实反馈；
- /move_action；
- /gripper_controller/follow_joint_trajectory。
全部可用后等待 2 秒，以低速 MoveIt 规划到 ready 关节角度，再打开夹爪。成功后以 transient-local QoS 发布：
- /agx_pick/ready_state_reached = true
这使稍后启动的协调器仍能获知 Step 1 已完成。
pick_coordinator.py
[pick_coordinator.py](agx_vision_pick/pick_coordinator.py) 是安全逻辑的核心，不是简单的“检测到就抓”。
它提供 8 个 agx_arm_msgs/action/Trigger Action：
- /agx_pick/check_ready
- /agx_pick/detect_low
- /agx_pick/detect_medium
- /agx_pick/detect_high
- /agx_pick/start
- /agx_pick/cancel
- /agx_pick/release
- /agx_pick/reset
start 前会检查：
- Step 1 ready 是否完成；
- joint1..joint6 与 gripper 的真实反馈是否完整；
- MoveIt、夹爪轨迹、笛卡尔路径、轨迹执行接口是否在线；
- 相机外参与 TCP 是否标记为已配置；
- 是否先到达 low/medium/high 的检测位；
- 检测位之后是否产生“新鲜、稳定、锁定、位于 base_link”的目标；
- 目标、预抓取点和最终 TCP 端点是否都在各自工作空间内。
成功抓取流程是：
检测位
→ 新鲜且锁定的目标
→ 冻结目标
→ MoveIt 到 10 cm pregrasp
→ 打开夹爪
→ 6 cm Cartesian approach
→ 闭合夹爪
→ 保持闭合，移动到 release-wait 位
→ HOLDING_RELEASE_READY
release 只能在 HOLDING_RELEASE_READY 状态执行：打开夹爪后回到全零 home。reset 则只允许在未持物时回到 ready。
配置文件
- [perception.yaml](config/perception.yaml)
  YOLO 模型参数、置信度 0.05、推理尺寸 416、目标类别、深度范围 0.10–1.20 m、稳定样本数、锁定时间、视觉工作空间等。
- [camera_extrinsics.yaml](config/camera_extrinsics.yaml)
  眼在手上标定结果：link6 → camera_link 的平移、四元数、RMS 误差和标定方法。当前标记为 configured: true。
- [ready.yaml](config/ready.yaml)
  启动 ready 姿态、夹爪张开宽度、速度、加速度与等待时间。
- [pick.yaml](config/pick.yaml)
  最重要的操作配置：检测位、抓取/释放位、夹爪开闭宽度、MoveIt 速度、工作空间、10 cm 预抓取距离、6 cm 笛卡尔末段、固定偏移和 TCP 工作空间。
注意一个文档与配置不一致点：主 README 中写的固定偏移是 [-0.004, -0.080, -0.073]，但实际运行生效的 [pick.yaml](config/pick.yaml) 当前值是 [-0.004, -0.030, -0.073]。以 YAML 为准；这是值得统一的安全参数说明。
