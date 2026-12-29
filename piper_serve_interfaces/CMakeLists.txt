cmake_minimum_required(VERSION 3.8)
project(piper_serve_interfaces)

# Build system and ROS interface generation dependencies
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# Generate ROS 2 action interfaces for towel grasping, wiping, and gripper release
rosidl_generate_interfaces(${PROJECT_NAME}
  "action/WipeTable.action"
  "action/GraspTowel.action"
  "action/ReleaseGripper.action"
)

# Export runtime dependency required by downstream Python/C++ packages
ament_export_dependencies(rosidl_default_runtime)
ament_package()
