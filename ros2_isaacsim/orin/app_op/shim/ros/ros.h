// Build shim: the APP-OP stage sources include <ros/ros.h> only for ROS_ERROR.
#pragma once
#include <cstdio>
#define ROS_ERROR(...) (std::fprintf(stderr, __VA_ARGS__), std::fprintf(stderr, "\n"))
#define ROS_ERROR_STREAM(x) (std::cerr << x << std::endl)
