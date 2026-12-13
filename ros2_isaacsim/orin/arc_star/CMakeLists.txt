# Arc* offline replay harness (see arc_star_replay.cpp). Detector sources fetched by
# fetch_sources.sh (pinned commit; only the sensor size changed).
cmake_minimum_required(VERSION 3.10)
project(arc_star_replay CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")   # upstream arc_star/CMakeLists.txt: -O3 -march=native
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)
set(TP ${CMAKE_SOURCE_DIR}/third_party/repo/arc_star)
include_directories(${TP}/include ${EIGEN3_INCLUDE_DIRS})
add_executable(arc_star_replay arc_star_replay.cpp ${TP}/src/arc_star_detector.cc)
target_link_libraries(arc_star_replay Threads::Threads)
