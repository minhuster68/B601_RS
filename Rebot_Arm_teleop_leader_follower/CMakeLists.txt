cmake_minimum_required(VERSION 3.8)
project(rebot_arm_teleop_leader_follower)

find_package(ament_cmake REQUIRED)

install(PROGRAMS scripts/leader_probe.py scripts/leader_joint_states.py scripts/leader_follower.py
        DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME} PATTERN "__pycache__" EXCLUDE)
install(FILES README.md DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(leader_follower test/test_leader_follower.py)
endif()

ament_package()
