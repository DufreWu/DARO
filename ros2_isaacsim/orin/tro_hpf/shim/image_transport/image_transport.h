#pragma once
#include <string>
#include <opencv2/core/core.hpp>
#include "ros/ros.h"
namespace image_transport {
struct Publisher {
  static long& count() { static long c = 0; return c; }
  static cv::Mat& last() { static cv::Mat m; return m; }
  void publish(const cv::Mat& m) const { ++count(); last() = m; }   // published intensity image
  void shutdown() {}
};
struct ImageTransport {
  explicit ImageTransport(const ros::NodeHandle&) {}
  Publisher advertise(const std::string&, int) { return Publisher(); }
};
}
