add_executable(
  partition_test
  partition_test.cc)
target_include_directories(
  partition_test
  PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(
  partition_test
  PRIVATE absl::check
  PRIVATE absl::core_headers
  PRIVATE GTest::gtest_main
  PRIVATE hwy
  PRIVATE hwy_contrib)
gtest_discover_tests(partition_test)
