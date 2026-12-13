# FARMS optical-flow offline replay harness (see farms_replay.cpp). Sources fetched by
# fetch_sources.sh (pinned commit, only an access specifier changed).
cmake_minimum_required(VERSION 3.10)
project(farms_replay CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_FLAGS_RELEASE "-O3")             # upstream CMakeLists sets no flags; -O3 as FA-Harris
add_compile_options(-w)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)
set(TP ${CMAKE_SOURCE_DIR}/third_party/repo)
include_directories(${TP}/include ${EIGEN3_INCLUDE_DIRS})
add_executable(farms_replay farms_replay.cpp ${TP}/src/vFlow.cpp ${TP}/src/Event.cpp ${TP}/src/FlowEvent.cpp)
target_link_libraries(farms_replay Threads::Threads)
