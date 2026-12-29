## AGX PnP

默认使用 `models/pnp.pt`。Pick action 的 `object_name` 会自动选择物品、移动到观察位、
等待稳定检测、锁定目标并抓取；启动后无需在 Step3 终端输入物品。Place 使用最后一次成功
Pick 的物品。

`models/fork_spoon.pt` is loaded as an optional second detector and only runs while fork or spoon
is selected. The fork recipe uses the segmented long axis to place the grasp point and align the
jaws; spoon remains detector-only until its grasp recipe is calibrated.

## One launch and runtime controls

From the ROS 2 workspace root, source `install/setup.bash` and start the pick-and-place profile:

```bash
ros2 launch agx_arm_bringup bringup.launch.py profile:=pick_place
```

The legacy `piper_pick_place all_in_one.launch.py` command remains available.
Use the runtime action to move to a calibrated view:

```bash
ros2 action send_goal --feedback /agx_pnp/move_to_view \
  piper_pick_place_interfaces/action/MoveToView '{view_name: watch_table}'
```

For rack perception, enable the second camera at launch with
`enable_robot_camera:=true robot_camera_serial:=SERIAL`. Activate the detector
when you need it and publish place frames from the latest valid observation:

```bash
ros2 service call /agx_pnp/rack/set_detection_enabled std_srvs/srv/SetBool '{data: true}'
ros2 topic echo /agx_pnp/rack/corners --once
ros2 service call /agx_pnp/rack/publish_place_targets std_srvs/srv/Trigger '{}'
```

The resident nodes publish `RackCorners` and the configured `place_*` TFs.
Use the same detection service with `data: false` to stop rack inference.
The standalone rack launches are for debugging with the all-in-one launch
stopped.

The existing `/agx_pnp/watch/push_rack` action keeps its recorded-pose behavior by default. To use
the added rack-centre alignment and Cartesian push, set `rack.rack_push.mode` to
`detection_guided` in the selected grasp-recipe YAML; that mode requires a fresh rack target from
the PnP perception node at the configured preplace pose.

使用 action：

```bash
ros2 action send_goal --feedback /agx_pnp/watch/pick \
  piper_pick_place_interfaces/action/Pick '{"object_name": "cup"}'
ros2 action send_goal --feedback /agx_pnp/watch/place \
  piper_pick_place_interfaces/action/Place '{}'
ros2 action send_goal --feedback /agx_pnp/watch/pull_rack \
  piper_pick_place_interfaces/action/PullRack '{}'
ros2 action send_goal --feedback /agx_pnp/watch/push_rack \
  piper_pick_place_interfaces/action/PushRack '{}'
```

详见[机械臂启动指南](../../ARM_VIEW_STARTUP.md)。
