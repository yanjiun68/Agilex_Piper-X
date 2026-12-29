cmake_minimum_required(VERSION 3.8)
project(piper_hri_interfaces)

# Dependencies required for interface code generation
find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# Generate ROS 2 actions, messages, and services for HRI coordination
rosidl_generate_interfaces(${PROJECT_NAME}
  "action/Point.action"
  "action/GrabBag.action"
  "action/PlaceBag.action"
  "msg/TargetSelection.msg"
  
  "srv/SelectTarget.srv"
  DEPENDENCIES builtin_interfaces
)

# Export runtime dependency for downstream packages
ament_export_dependencies(rosidl_default_runtime)
ament_package()
