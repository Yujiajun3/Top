cmake_minimum_required(VERSION 3.0.2)
project(path_finder)

add_compile_options(-std=c++14)
set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -g ")
set(PCL_DIR /usr/lib/x86_64-linux-gnu/cmake/pcl)
find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  occ_grid
  self_msgs_and_srvs
  sensor_msgs
  pcl_ros
  pcl_conversions
  geometry_msgs
)

find_package(Eigen3 REQUIRED)
find_package(PCL 1.7 REQUIRED)

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES path_finder
  CATKIN_DEPENDS occ_grid
#  DEPENDS system_lib
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)

add_executable(${PROJECT_NAME}
  src/test_planner.cpp
  src/kdtree.c
)

add_executable(random_goal
  src/random_goal.cpp
)

target_link_libraries(${PROJECT_NAME}
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
)

target_link_libraries(random_goal
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
)