cmake_minimum_required(VERSION 3.8)
project(piper_hri)

# Build dependencies
find_package(ament_cmake REQUIRED)

# Install top-level bringup launch files
install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME})

ament_package()
