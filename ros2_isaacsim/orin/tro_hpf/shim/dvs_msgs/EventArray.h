#pragma once
#include <vector>
#include <boost/shared_ptr.hpp>
#include "dvs_msgs/Event.h"
namespace dvs_msgs {
struct EventArray {
  uint32_t height = 0, width = 0;
  std::vector<Event> events;
  typedef boost::shared_ptr<const EventArray> ConstPtr;
};
}
