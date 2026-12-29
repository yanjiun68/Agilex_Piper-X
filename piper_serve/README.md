# AGX Wipe Table

独立 ROS 2 package：RealSense 检测毛巾、抓取毛巾，以及按固定关节轨迹擦桌。它只调用
`agx_arm_ros` 暴露的接口，不修改任何底层 AGX driver、URDF 或 MoveIt 配置。

## 启动

```bash
# 从 ROS 2 工作空间根目录运行。
source /opt/ros/humble/setup.bash
colcon build --packages-up-to piper_serve
source install/setup.bash
ros2 launch piper_serve all_in_one.launch.py
```

也可分三步启动：

```bash
ros2 launch piper_serve step1_robot.launch.py
ros2 launch piper_serve step2_perception.launch.py
ros2 launch piper_serve step3_wipe.launch.py
```

Step 1 保留原来的 CAN、AGX driver、ros2_control、MoveIt 和 RViz 启动过程；在反馈和
控制器就绪后，自动移动到 `joint1..joint6 = [0, 82, -104, 0, 70, 2]` 度，并张开夹爪。

Step 2 默认 `show_detection_view:=true`，模型为 `models/towel.pt`。检测节点以毛巾
bounding box 的精确中心取得 aligned-depth 三维点，并发布到 `base_link`。

## Step 3 actions

```bash
# 35°,99°,-98°,-1°,70°,1° → 0°,99°,-98°,-1°,70°,1° → -35°,99°,-98°,-1°,70°,1°
# 然后重复一次，最后到 MoveIt 的 home state。
ros2 action send_goal --feedback \
  /agx_wipe_table/wipe \
  piper_serve_interfaces/action/WipeTable '{}'

# 打开夹爪。
ros2 action send_goal --feedback \
  /agx_wipe_table/release \
  piper_serve_interfaces/action/ReleaseGripper '{}'

# 等待稳定且锁定的毛巾，再抓取。
ros2 action send_goal --feedback \
  /agx_wipe_table/grasp \
  piper_serve_interfaces/action/GraspTowel '{}'
```

`grasp` 会以 AGX MoveIt 实际提供的末端链接 `tcp_link`（未修改底层模型）对准毛巾中心。
默认安全模式绝不会将 TCP 命令到该 depth point：它保持至少 6 cm 的目标距离和至少
5 cm 的 base-frame 垂直净空；若目标不在 TCP 下方或没有足够净空，action 会拒绝执行。
这意味着平放毛巾可能无法被夹起，但不会再以位置控制硬压向桌面。

这些值位于 `config/wipe.yaml` 的 `min_target_standoff_m` 与
`min_vertical_clearance_m`。未建立经过验证的桌面 collision model、TCP 标定和接触/力控前，
不要关闭 `safe_grasp_enabled` 或减小这两个值。实体急停仍是必须的安全措施。
状态可由下列 topic 查看：

```bash
ros2 topic echo /agx_wipe_table/state
ros2 topic echo /agx_wipe_table/perception_status
```

Action 终端会持续显示 feedback，并在结束时返回真实的 `success` / `message` result；
可用以下方式取消当前动作：

```bash
ros2 run piper_serve cancel_wipe_action grasp
```

ROS 2 Humble 的 `ros2 action` 没有 `cancel` 子命令；上述工具使用标准 Action
取消协议。每个新终端都必须按“启动”章节的顺序 source，特别是最后一条
工作空间根目录下的 `source install/setup.bash`，否则自定义 action 类型会显示为 invalid。

机械臂附近有人或工作台环境未确认时，请勿发送运动 action，并始终保持实体急停可用。
