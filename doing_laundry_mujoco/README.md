# PiPER tabletop simulations

This package runs the table-mounted PiPER arm in either the laundry or
serving-breakfast world. The ROS 2 node publishes simulated joint states
and accepts joint trajectory and reset requests. Both scenes also open
directly in the MuJoCo viewer.

## Build and launch with ROS 2 Humble

The launch uses the workspace's `mujoco_sim` and `agx_arm_moveit` packages
for the PiPER robot model and MoveIt configuration. Build those packages
with the workspace first if they are missing from your overlay.

In terminal 1, from the workspace root:

```bash
source /opt/ros/humble/setup.bash
# Install MuJoCo into the Python environment used by ROS 2 if needed.
python3 -m pip install 'mujoco==3.17.0'
colcon build --packages-select doing_laundry_mujoco
source install/setup.bash
ros2 launch doing_laundry_mujoco simulation.launch.py
```

The default launch opens the laundry scene. Press Ctrl+C to stop it before
starting the breakfast scene on the same ROS graph.

```bash
ros2 launch doing_laundry_mujoco simulation.launch.py world:=serving_breakfast_mujoco
```

### Plan in RViz2

By default the launch opens both MuJoCo and RViz2. In RViz2, use the
**MotionPlanning** display and select **piper_arm** as the planning group.
Set the start state to **Current**, drag the end-effector goal marker,
and click **Plan** to preview the trajectory.

Use **Plan & Execute** to send the trajectory to the simulated arm.
The RViz configuration starts with velocity and acceleration scaling at
1.0, using the PiPER limits in the simulation's MoveIt configuration.
The simulated arm compensates for its own weight so the position
controller can hold its target. The simulator logs the planned duration
and progress in simulation seconds. Cloth contact can make execution
take considerably longer in wall time. Wait for **Trajectory completed**
before sending another goal, or use **Stop** to cancel the active trajectory.

For a planning-only session, launch with:

```bash
ros2 launch doing_laundry_mujoco simulation.launch.py allow_execution:=false
```

MoveIt uses the simulated joint states and sends trajectories to
`/piper_mujoco/follow_joint_trajectory`. Use the separate gripper goal below
to open or close the fingers. Check the perceived planning scene and the
MuJoCo view before executing a path near the table or basket.

| Launch argument | Default | Effect |
| --- | --- | --- |
| `viewer` | `true` | Open the MuJoCo window. |
| `rviz` | `true` | Open RViz2 when MoveIt is enabled. |
| `moveit` | `true` | Start MoveIt and publish the robot transforms. |
| `allow_execution` | `true` | Enable MoveIt trajectory execution through MuJoCo. |
| `enable_octomap` | `true` | Publish overhead depth points and build the MoveIt occupancy map. |
| `depth_backend` | `egl` | Select the offscreen depth renderer. Use `glfw` if EGL fails and a desktop display is available. |

For headless planning use `viewer:=false rviz:=false`. For the simulation
node alone use `viewer:=false moveit:=false`. List all options with
`ros2 launch doing_laundry_mujoco simulation.launch.py --show-args`.

### Inspect the 3D occupancy map

The fixed MuJoCo **overhead** camera renders depth at up to 2 Hz. The node
uses MuJoCo segmentation to discard pixels that hit the PiPER arm before
publishing `/piper_mujoco/overhead/points`. MoveIt applies its robot
self-filter as well and integrates the remaining measurements
into a 2 cm OctoMap in the `world` frame. The occupancy map is part of
MoveIt's planning scene and affects collision checking.

In RViz, expand **MotionPlanning → Scene Geometry** and enable **Show Scene
Geometry**. Select **Occupied Voxels** under the voxel rendering options.
To inspect the input separately, add a **PointCloud2** display and select
`/piper_mujoco/overhead/points`.

```bash
ros2 topic hz /piper_mujoco/overhead/points
ros2 param get /move_group octomap_resolution
```

Allow time for the first scan after launch. MoveIt only observes surfaces
visible from above. Thin fabric and occluded surfaces may be incomplete.
Voxels can persist behind occlusions. After resetting or rearranging the
scene, clear the accumulated map if stale voxels remain:

```bash
ros2 service call /clear_octomap std_srvs/srv/Empty '{}'
```

The next depth scans rebuild the map. Use `enable_octomap:=false` to
disable depth rendering and occupancy mapping.

## Control the simulation

In terminal 2, from the workspace root:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 topic echo /piper_mujoco/joint_states --once
```

### Move a joint

Move `joint1` to 0.15 radians over one second of simulation time.

```bash
ros2 action send_goal /piper_mujoco/follow_joint_trajectory \
  control_msgs/action/FollowJointTrajectory \
  '{trajectory: {joint_names: [joint1], points: [{positions: [0.15], time_from_start: {sec: 1}}]}}'
```

The CLI reports `SUCCEEDED` and `error_code: 0` when the joint reaches its
target. Use `joint1` through `joint6` for the arm. Each point needs one
position per named joint and a strictly increasing `time_from_start`.
The initial waypoint may be at time zero. Leave the trajectory header
stamp, velocity, acceleration and effort fields at their defaults.

### Open the gripper

Send both finger positions in metres. The simulated finger coupling
requires equal and opposite values.

```bash
ros2 action send_goal /piper_mujoco/follow_joint_trajectory \
  control_msgs/action/FollowJointTrajectory \
  '{trajectory: {joint_names: [gripper_joint1, gripper_joint2], points: [{positions: [0.02, -0.02], time_from_start: {sec: 1}}]}}'
```

A positive first-finger target and the matching negative second-finger
target open the jaws. Use zero for both fingers to close them.

### Reset the scene

```bash
ros2 service call /piper_mujoco/reset std_srvs/srv/Trigger '{}'
```

A successful reset returns `success: true` and restores the selected
world's initial arm and object states. Reset aborts a running trajectory.
Send a new goal after the service responds.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Package unavailable | Build from the workspace root and source `install/setup.bash` in each terminal. |
| CLI keeps waiting | Check that the launch process is still running and both terminals use the same `ROS_DOMAIN_ID`. Check discovery with `ros2 action list -t` and `ros2 service list -t`. |
| Goal rejected | Check joint names, joint ranges, waypoint times and finger coupling. Wait for the active goal to finish before sending another. |
| Viewer cannot open | Relaunch with `viewer:=false` and use the same ROS commands. |

The bridge uses linear position interpolation and a fixed final tolerance
of 0.01 in each joint's units. Contact-heavy scenes may progress more
slowly than wall time. MoveIt plans arm motion. Perception and autonomous
folding or pouring require their own integration.

## Standalone viewer

Run from this directory in the source checkout. Both standalone MJCF files
use relative mesh paths into `../../../GPSR/mujoco_sim/worlds/assets`.
Keep that directory in place. No ROS nodes or hardware connections are needed.

```bash
python3 -m pip install 'mujoco==3.17.0' numpy
python3 -m mujoco.viewer --mjcf=doing_laundry_mujoco.xml
python3 -m mujoco.viewer --mjcf=serving_breakfast_mujoco.xml
```

Select the **overview** or **overhead** camera in the viewer. The arm, wrist
RGB-D camera, finger contact pads, position actuators and finger coupling
come from `piper_pick_place_training.xml`. The base is fixed to the workbench
at (0, 0, 0.75) m. Use the six `hold/joint1` through `hold/joint6` controls
in radians. Set `hold/gripper_joint1` and `hold/gripper_joint2` to equal
and opposite positions (+d and −d, with d from 0 to 0.05 m).
Use the 0.5 ms model step and allow the objects to settle before grasping.
These contact-heavy worlds can run slower than real time.

## Doing laundry

[Table and arm](overview.jpg) · [Shirt in basket](basket.jpg)

The **basket** camera looks down on the shirt. The ventilated basket stays
fixed on the +Y side of the table. The clear surface toward −Y is intended
for folding. The child-sized garment spans about 38 × 31 cm. Its 45 g mass
is distributed over two flexible panels joined along the shoulders, sides
and undersleeves. The neck, sleeves and hem remain open. Both panels move
freely with no pins. Read the 526 simulated vertices in `data.flexvert_xpos`.

The shell uses MuJoCo membrane and bending elasticity, self-contact and
friction. The initial effective Young's modulus is 60 kPa, Poisson ratio
0.3 and shell thickness 0.85 mm. The 2.5 mm collision radius and 9 mm
initial panel spacing provide numerical clearance. The mesh resolves
centimetre-scale folds. Its isotropic response, contact thickness and
friction are simulation estimates, not measured textile properties.

## First laundry exercise

The first exercise is to pinch the hem, lift it a few centimetres, and
release it into the basket. Use the ROS launch with the viewer enabled.
The viewer is for positioning the arm visually. ROS action goals control
the jaws and can replay joint positions you record.

### 1. Launch and prepare two terminals

From the workspace root in terminal 1:

```bash
source /opt/ros/humble/setup.bash
# Install once if MuJoCo is missing from this Python environment.
python3 -m pip install 'mujoco==3.17.0'
colcon build --packages-select doing_laundry_mujoco
source install/setup.bash
ros2 launch doing_laundry_mujoco simulation.launch.py
```

From the same workspace root in terminal 2:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 action list -t
ros2 topic echo /piper_mujoco/joint_states --once
```

Wait for the shirt to settle. Use the **overview** camera to see the
gripper's height and clearance from the rim. Use **basket** to locate the
shirt edge in the horizontal plane. You can also orbit the free camera
to see the jaws from the side.

### 2. Open the jaws and approach the shirt

In terminal 2, define a helper that takes the first finger's opening in
metres and commands the second finger to the opposite position:

```bash
set_simulated_gripper_opening() {
  ros2 action send_goal /piper_mujoco/follow_joint_trajectory \
    control_msgs/action/FollowJointTrajectory \
    "{trajectory: {joint_names: [gripper_joint1, gripper_joint2], points: [{positions: [$1, -$1], time_from_start: {sec: 1}}]}}"
}

set_simulated_gripper_opening 0.02
```

In the viewer, expand **Control** and use the `hold/joint1` through
`hold/joint6` sliders. Move one slider at a time and let the arm settle
after each change. `joint1` rotates the base. Use `joint2` and `joint3`
to bring the gripper above the basket and use the wrist joints to align
the jaws across the hem. Start above the basket rim. Pick a free section
of hem on the side nearer the arm and avoid the corners for the first
attempt.

Lower in small increments until the two pads straddle the loose edge.
Check from the side that the pads clear the basket floor and from above
that one pad is on each side of the edge. Keep the rim clear throughout
the approach.

### 3. Pinch and test the grasp

Hold the arm steady and close the gripper:

```bash
set_simulated_gripper_opening 0.0
```

Raise the gripper about 2–3 cm using small arm slider movements. Watch
whether the hem rises with the jaws and the rest of the shirt drapes
below. A completed gripper action reports position tracking. Use the
visible lift to confirm that the jaws acquired the cloth.

If the hem slips out or stays on the floor of the basket, open the jaws,
back away, and approach a more accessible edge. If a finger touches the
basket, open and lift vertically before moving sideways.

### 4. Release, reset, or try a transfer

For the first attempt, lower the shirt back into the basket and run
`set_simulated_gripper_opening 0.02`. For a transfer, lift until the
**lowest hanging part of the shirt** clears the rim, then move slowly
toward the empty tabletop on the opposite side of the arm's working
area. Keep the shirt clear of the rim while moving. Lower over the
tabletop, open the jaws, and raise the arm away from the cloth.

Restore the starting state at any time:

```bash
ros2 service call /piper_mujoco/reset std_srvs/srv/Trigger '{}'
```

### 5. Record joint poses for repeat attempts

At each useful pose, such as above the hem, at the pinch, and after the
lift, run:

```bash
ros2 topic echo /piper_mujoco/joint_states --once
```

Record the six arm positions in the order `joint1` to `joint6`. You can
replay a pose using the [joint trajectory command](#move-a-joint). Put the
six joint names in `joint_names` and the six recorded values in
`positions`, in the same order. For the first replay, start from the
same state and send one waypoint at a time so you can check clearances.
The action interpolates in joint space and does not plan a
collision-free path.

The physics fixture verified a hem lift using an applied force. The
walkthrough uses manual contact positioning, and a complete gripper
pickup and transfer still need to be demonstrated in the viewer.

## Serving breakfast

[Carton](carton.jpg) · [Settled cereal](contents.jpg)

The **carton** and **contents** cameras show the print and open mouth.
The free carton uses the 140 × 50 × 178 mm dimensions of the reference
`sources/robocup25_cereal.sdf`. Its broad faces carry original simulated
artwork inspired by [Nestlé Koko Krunch Singapore](https://www.nestle-cereals.com/sg/cereals/koko-krunch/original).
The board and folded-open flaps are rigid. There is no inner bag.
The serving contains 180 individually movable bear-shaped puffs
(`cereal_000` to `cereal_179`) weighing 0.17 g each, or 30.6 g total.
Six irregular mesh variants have convex hull contacts, rolling and torsional
friction. Piece properties, print and fill are approximations for training.
The free bowl uses a solid bottom, 40 sloping wall sections and a rounded rim.

## Checks and regeneration

Run `python3 verify.py` for headless checks. It pulls and releases a hem
patch, checks upright containment, then prescribes a lift and tilt of the
carton and counts pieces in the bowl. These are physics fixtures. They do
not exercise a learned policy or verify autonomous robot grasps.

The XML and textures are ready to use. To regenerate them from the reference
world run `python3 generate.py` with Pillow and DejaVu Sans Bold installed.

## ROS 2 node flow

```text
Load the selected world and start the optional viewer
On a trajectory goal:
    Validate joint names, positions, times and finger coupling
    If the goal is valid and the simulator is idle, start the trajectory
On every timer tick:
    Interpolate active joint targets and step MuJoCo
    Finish when the arm reaches the target or the tolerance deadline passes
    Publish joint states and refresh the viewer
On reset:
    Abort the active trajectory and restore initial simulation state
```
