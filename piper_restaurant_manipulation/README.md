## AGX Restaurant

启动后，在 Step3 的终端输入物品名称。系统会自动到观察位置、等待稳定检测并锁定目标：
`banana`、`apple`、`strawberry`、`sardin`、`lemon` 使用 `watch_table`，其他物品使用
`watch_front`。

锁定成功后仅使用两个 action：

```bash
ros2 action send_goal --feedback /agx_restaurant/watch/pick \
  piper_restaurant_manipulation_interfaces/action/Pick '{}'
ros2 action send_goal --feedback /agx_restaurant/watch/place \
  piper_restaurant_manipulation_interfaces/action/Place '{}'
```

两个 action 没有调用顺序限制；锁定目标会持续保留，因而可重复调用 Pick。详见[机械臂启动指南](../../ARM_VIEW_STARTUP.md)。
