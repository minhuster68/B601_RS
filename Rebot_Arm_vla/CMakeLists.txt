cmake_minimum_required(VERSION 3.8)
project(rebot_arm_vla)

find_package(ament_cmake REQUIRED)

install(PROGRAMS
  scripts/episode_recorder.py
  scripts/inspect_episode.py
  scripts/convert_hdf5_to_lerobot.py
  scripts/policy_worker.py
  scripts/policy_runner.py
  DESTINATION lib/${PROJECT_NAME}
)
install(FILES
  scripts/episode_io.py
  scripts/policy_common.py
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY config launch notebooks
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
)
install(FILES README.md DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(episode_io test/test_episode_io.py)
  ament_add_pytest_test(recorder_helpers test/test_recorder_helpers.py)
  ament_add_pytest_test(convert_hdf5_to_lerobot test/test_convert_hdf5_to_lerobot.py)
  ament_add_pytest_test(train_colab_notebook test/test_train_colab_notebook.py)
  ament_add_pytest_test(policy_inference test/test_policy_inference.py)
endif()

ament_package()
