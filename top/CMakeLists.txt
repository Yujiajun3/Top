cmake_minimum_required(VERSION 2.8.3)

project(top)
# set(CMAKE_CXX_FLAGS "-std=c++20")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_BUILD_TYPE "debug")

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -fPIC -g")
set(CMAKE_CXX_FLAGS_DEBUG "-O1 -Wall -fPIC -g")
# set(CMAKE_PREFIX_PATH "/usr/local")
# find_package(PCL 1.8 REQUIRED)
find_package(Eigen3 3.4.0 REQUIRED)
find_package(ompl REQUIRED)
find_package(OpenMP REQUIRED)
find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  geometry_msgs
  sensor_msgs
  visualization_msgs
  message_generation
  pcl_ros
)

include_directories(
    ${catkin_INCLUDE_DIRS}
    ${OMPL_INCLUDE_DIRS}
    ${Eigen3_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
    include
    /usr/include/python3.8  
    /usr/include/libdwarf
    /usr/include/elfutils
)
message(STATUS ${Eigen3_INCLUDE_DIRS})

# Generate messages in the 'msg' folder
add_message_files(
  FILES
  PolyTraj.msg
  PolyTrajSer.msg
  )

# Generate added messages and services with any dependencies listed here
generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
  sensor_msgs
  visualization_msgs
)

catkin_package(
  CATKIN_DEPENDS roscpp std_msgs geometry_msgs sensor_msgs visualization_msgs message_runtime
)

# time record
add_custom_target(time_record
  COMMAND ${CMAKE_COMMAND} -E echo "Build started at: `date`" > ${CMAKE_CURRENT_SOURCE_DIR}/build_time.log
  COMMAND ${CMAKE_COMMAND} -E echo "Build ended at: `date`" >> ${CMAKE_CURRENT_SOURCE_DIR}/build_time.log
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(global_planning src/global_planning.cpp src/top_optimizer.cpp src/path_setup.cpp src/config.cpp)
add_executable(simple_goal_pub src/simple_goal_pub.cpp)
add_executable(pcl_pub src/pcl.cpp)
add_executable(simple_path_pub src/simple_path_pub.cpp)

add_dependencies(global_planning
  time_record
)

# target_compile_definitions(global_planning PRIVATE YJJ_TEST)
target_compile_definitions(global_planning 
  PRIVATE 
  TRAJ_SPLIT 
  DEBUG_FLAG
  # USE_PARALLEL
  # ADD_HOOK
  # YJJ_TEST
)

target_link_libraries(global_planning
  ${OMPL_LIBRARIES}
  ${catkin_LIBRARIES}
  tbb
  dw
  OpenMP::OpenMP_CXX
)
target_link_libraries(simple_goal_pub ${catkin_LIBRARIES})

target_link_libraries(pcl_pub ${PCL_LIBRARIES}  ${catkin_LIBRARIES})

target_link_libraries(simple_path_pub ${catkin_LIBRARIES})
### for rospy
catkin_install_python(PROGRAMS scripts/main.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
) 