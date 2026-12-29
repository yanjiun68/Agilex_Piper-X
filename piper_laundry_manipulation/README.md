## AGX Laundry

启动后可调用固定轨迹的 Place action：

```bash
ros2 action send_goal --feedback /agx_laundry/watch/place \
  piper_laundry_manipulation_interfaces/action/Place '{}'
```

详见[机械臂启动指南](../../ARM_VIEW_STARTUP.md)。
