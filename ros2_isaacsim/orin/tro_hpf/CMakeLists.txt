# TRO APP-1 (Scheerlinck high-pass filter) offline replay with the TRO application model
# (see tro_replay.cpp). Upstream sources fetched by fetch_sources.sh (unchanged).
cmake_minimum_required(VERSION 3.10)
project(tro_hpf CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_FLAGS_RELEASE "-O3")     # catkin Release default
add_compile_options(-w)
find_package(OpenCV REQUIRED core imgproc imgcodecs)
find_package(Threads REQUIRED)
set(TP ${CMAKE_SOURCE_DIR}/third_party/repo/pure_event_reconstruction)
include_directories(${CMAKE_SOURCE_DIR}/shim ${TP}/include ${OpenCV_INCLUDE_DIRS})
add_executable(tro_hpf_replay tro_replay.cpp ${TP}/src/pure_event_reconstruction.cpp)
target_link_libraries(tro_hpf_replay ${OpenCV_LIBS} Threads::Threads)
# OpenCV 4: C constants used upstream (CV_BayerBG2BGR_EA, CV_SORT_EVERY_ROW)
target_compile_options(tro_hpf_replay PRIVATE "SHELL:-include opencv2/imgproc/types_c.h" "SHELL:-include opencv2/core/core_c.h")
