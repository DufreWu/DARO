// dynamic_reconfigure shim: setCallback() applies the .cfg defaults once, as the real server does.
#pragma once
#include <boost/function.hpp>
#include "ros/ros.h"
namespace dynamic_reconfigure {
template <class Config> struct Server {
  typedef boost::function<void(Config&, uint32_t)> CallbackType;
  explicit Server(const ros::NodeHandle&) {}
  void setCallback(const CallbackType& cb) { Config c; cb(c, 0); }
};
}
