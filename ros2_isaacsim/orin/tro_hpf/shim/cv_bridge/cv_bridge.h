// cv_bridge shim: the image is built exactly as upstream; toImageMsg() returns the image and
// publish() only keeps the last one (no ROS transport in the offline replay).
#pragma once
#include <string>
#include <opencv2/core/core.hpp>
#include "ros/ros.h"
namespace cv_bridge {
struct Header { ros::Time stamp; };
struct CvImage {
  std::string encoding; cv::Mat image; Header header;
  cv::Mat toImageMsg() const { return image; }   // published image (no ROS transport)
};
}
