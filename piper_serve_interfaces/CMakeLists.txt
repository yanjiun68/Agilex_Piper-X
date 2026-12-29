cmake_minimum_required(VERSION 3.8)
project(piper_serve_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/WipeTable.action"
  "action/GraspTowel.action"
  "action/ReleaseGripper.action"
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
