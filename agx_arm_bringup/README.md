# PiPER arm bringup profiles

`agx_arm_bringup` is the public ROS 2 launch for the PiPER task packages.
Choose one profile for the connected arm. Each hardware profile starts the
arm, MoveIt, wrist RGB-D camera, and the selected perception and task components.

## Build and launch

Run from the ROS 2 workspace root in a fresh Humble terminal.

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-up-to agx_arm_bringup
source install/setup.bash
ros2 launch agx_arm_bringup bringup.launch.py profile:=restaurant
```

Omit `profile` to launch pick-and-place. Use `--show-args` to list the accepted
arguments and defaults without starting the arm.

```bash
ros2 launch agx_arm_bringup bringup.launch.py --show-args
```

## Available profiles

| Profile | Task package | Operation | Default view | Wrist image topic prefix |
| --- | --- | --- | --- | --- |
| `pick_place` **(default)** | `piper_pick_place` | Pick, place, and rack handling | `watch_front` | `/arm_camera/arm_camera` |
| `vision_pick` | `agx_vision_pick` | Vision-guided grasping | `ready` | `/camera/camera` |
| `laundry` | `piper_laundry_manipulation` | Laundry manipulation | `watch_front` | `/arm_camera/arm_camera` |
| `restaurant` | `piper_restaurant_manipulation` | Restaurant item manipulation | `watch_front` | `/arm_camera/arm_camera` |
| `wipe` | `piper_serve` | Towel grasping and table wiping | `wipe_ready` | `/camera/camera` |
| `seat_pointing` | `agx_point_seat` | Seat detection and pointing | `ready` | `/arm_camera/arm_camera` |

The RGB and aligned depth topics append `/color/image_raw` and
`/aligned_depth_to_color/image_raw` to the listed prefix.

## Startup motion and camera selection

The hardware default can move the physical arm automatically. Clear the arm's
workspace before launching. The view move waits for live RGB and aligned depth
frames, joint feedback, and MoveIt. If the readiness check times out, the
startup node reports which inputs are missing and skips the motion.

Use `move_to_view:=false` to inspect bringup without sending the startup move.
Vision pick and wiping still require their ready-state signal before accepting
their gated task actions.

```bash
ros2 launch agx_arm_bringup bringup.launch.py profile:=restaurant move_to_view:=false
```

| Launch argument | Default | Effect |
| --- | --- | --- |
| `profile` | `pick_place` | Selects the task package and its defaults. |
| `backend` | `hardware` | Use hardware or attach pick-and-place to an existing simulation. |
| `move_to_view` | `true` | Request the recorded view at hardware startup. |
| `startup_view` | Profile default | Selects an existing calibrated pose in the profile's configuration. |
| `startup_timeout_s` | `60.0` | Limits how long startup waits for readiness. |
| `startup_color_topic`, `startup_depth_topic` | Profile image topics | Selects the topics checked for view readiness. This does not remap the detector. |
| `arm_camera_serial` | Profile default | Selects a specific wrist RealSense. |
| `enable_robot_camera` | `false` | Starts a second RealSense for hardware pick-and-place. |
| `robot_camera_serial` | Empty | Supplies the second camera's serial when that camera is enabled. |

This command selects the calibrated bowl observation pose. Replace
`YOUR_WRIST_SERIAL` with your camera serial.

```bash
ros2 launch agx_arm_bringup bringup.launch.py profile:=pick_place \
  startup_view:=watch_bowl_top arm_camera_serial:=YOUR_WRIST_SERIAL
```

## Simulation

Only `pick_place` supports `backend:=simulation`. Start the compatible
simulated arm, MoveIt, and camera publishers first. The launch attaches the
pick-and-place task nodes to that graph. This mode skips hardware drivers and
automatic startup view motion.

```bash
ros2 launch agx_arm_bringup bringup.launch.py profile:=pick_place backend:=simulation
```

## Find the task interfaces

Use a second terminal with the same workspace sourced to inspect the active
profile's ROS interfaces.

```bash
ros2 node list
ros2 action list -t
ros2 service list -t
```

For named view goals, rack services, camera checks, and standalone diagnostics,
see the [camera-gated arm startup guide](../../ARM_VIEW_STARTUP.md).
The profile dispatcher lives in [bringup.launch.py](launch/bringup.launch.py).

## Launch flow

```text
Select the profile and load its task components
Apply explicit camera and startup pose overrides
If simulation is selected:
    Require the pick_place profile
    Attach task nodes to the simulated ROS graph
Otherwise:
    Start the arm, MoveIt, and the wrist RGB-D camera
    If automatic view motion is enabled:
        Wait for live camera frames, joint feedback, and MoveIt
        Move to the recorded view when ready
        Report missing inputs and skip the move on timeout
    Use the profile's actions and services for task operation
```
