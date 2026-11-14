cmake_minimum_required(VERSION 3.14.4)
project(lunabot_mpc)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(lunabot_msgs REQUIRED)

# ROS-free controller core (Eigen only), so it can be tested and reused anywhere
add_library(lunabot_mpc_core STATIC
  src/qp_solver.cpp
  src/ltv_mpc.cpp
  src/safety_filter.cpp
)
target_include_directories(lunabot_mpc_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(lunabot_mpc_core PUBLIC Eigen3::Eigen)
set_target_properties(lunabot_mpc_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(ltv_mpc_node src/ltv_mpc_node.cpp)
target_link_libraries(ltv_mpc_node lunabot_mpc_core)
ament_target_dependencies(ltv_mpc_node rclcpp std_msgs geometry_msgs nav_msgs lunabot_msgs)

install(TARGETS ltv_mpc_node
  DESTINATION lib/${PROJECT_NAME})
install(TARGETS lunabot_mpc_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib)
install(DIRECTORY include/
  DESTINATION include)

if(BUILD_TESTING)
  # Closed-loop simulation tests of the controller core (no ROS needed)
  add_executable(test_ltv_mpc test/test_ltv_mpc.cpp)
  target_link_libraries(test_ltv_mpc lunabot_mpc_core)
  add_test(NAME test_ltv_mpc COMMAND test_ltv_mpc)
endif()

ament_package()
