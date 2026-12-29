cmake_minimum_required(VERSION 3.8)
project(piper_pick_place_interfaces)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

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

ament_export_dependencies(rosidl_default_runtime)
ament_package()
