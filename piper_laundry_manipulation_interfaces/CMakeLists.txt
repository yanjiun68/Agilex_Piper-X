# Build configuration for laundry action interface generation.
cmake_minimum_required(VERSION 3.8)
project(piper_laundry_manipulation_interfaces)

# Dependencies: ament build system, ROS IDL generator, and message packages used by actions.
find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

# Generate C++/Python ROS 2 action interfaces under piper_laundry_manipulation_interfaces/action.
rosidl_generate_interfaces(${PROJECT_NAME}
  "action/Basket.action"
  "action/Fold.action"
  "action/PickBasket.action"
  "action/PickWasher.action"
  "action/Place.action"
  "action/Stack.action"
  DEPENDENCIES geometry_msgs std_msgs
)

# Export runtime IDL support for downstream consumers and finalize the ament package.
ament_export_dependencies(rosidl_default_runtime)
ament_package()
