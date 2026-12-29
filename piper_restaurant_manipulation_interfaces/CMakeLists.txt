cmake_minimum_required(VERSION 3.8)
project(piper_restaurant_manipulation_interfaces)

# Build and interface generation dependencies
find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

# Generate ROS 2 action and service interfaces
rosidl_generate_interfaces(${PROJECT_NAME}
  "action/Pick.action"
  "action/Place.action"
  "srv/SelectObject.srv"
  DEPENDENCIES geometry_msgs std_msgs
)

# Export runtime dependency for downstream interface consumers
ament_export_dependencies(rosidl_default_runtime)
ament_package()
