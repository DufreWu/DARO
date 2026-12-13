// Minimal ROS shim for the offline replay (no ROS runtime): NodeHandle parameters from a static
// map, ros::Time. Only what pure_event_reconstruction uses.
#pragma once
#include <map>
#include <string>
#include <cstdint>
#define BOOST_BIND_GLOBAL_PLACEHOLDERS   // ROS 1 exposes boost::bind placeholders globally
#include <boost/bind.hpp>
#include <boost/shared_ptr.hpp>
namespace ros {
struct Time {
  double s = 0;
  Time() {}
  explicit Time(double v) : s(v) {}
  double toSec() const { return s; }
};
struct NodeHandle {
  NodeHandle() {}
  explicit NodeHandle(const std::string&) {}
  static std::map<std::string, double>& dparams() { static std::map<std::string, double> m; return m; }
  static std::map<std::string, std::string>& sparams() { static std::map<std::string, std::string> m; return m; }
  bool getParam(const std::string& k, double& v) const { auto it = dparams().find(k); if (it == dparams().end()) return false; v = it->second; return true; }
  bool getParam(const std::string& k, std::string& v) const { auto it = sparams().find(k); if (it == sparams().end()) return false; v = it->second; return true; }
};
}  // namespace ros
