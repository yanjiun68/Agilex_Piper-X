cmake_minimum_required(VERSION 3.8)
project(piper_pick_place_interfaces)

# Dependencies for interface code generation and standard message types
find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

# Generate ROS 2 actions, messages, and services for piper_pick_place
rosidl_generate_interfaces(${PROJECT_NAME}
  "action/Pick.action"
  "action/MoveToView.action"
  "action/Place.action"
  "action/PullRack.action"
  "action/PushRack.action"
  "msg/RackCorners.msg"
  "srv/SelectObject.srv"
  DEPENDENCIES geometry_msgs std_msgs
)

# Export runtime dependencies and register the package with ament
ament_export_dependencies(rosidl_default_runtime)
ament_package()
