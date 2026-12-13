# FA-Harris offline replay harness (see fa_harris_replay.cpp). Detector sources are copied by
# fetch_sources.sh (sensor size set to 346x260, nothing else changed).
cmake_minimum_required(VERSION 3.10)
project(fa_harris_replay CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_FLAGS_RELEASE "-O3")             # original package: -std=c++11 -O3 -fopenmp
add_compile_options(-Wno-unused-variable)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)
set(TP ${CMAKE_SOURCE_DIR}/third_party)
include_directories(${CMAKE_SOURCE_DIR}/shim ${TP}/include ${EIGEN3_INCLUDE_DIRS})
add_executable(fa_harris_replay fa_harris_replay.cpp ${TP}/src/fa_harris_detector_cpu.cpp)
target_link_libraries(fa_harris_replay Threads::Threads)
