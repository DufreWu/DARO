#pragma once
#include <cstdint>
#include "ros/ros.h"
namespace dvs_msgs { struct Event { uint16_t x = 0, y = 0; ros::Time ts; bool polarity = false; }; }
