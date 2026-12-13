// Build shim with the layout of dvs_msgs/Event and EventArray; ts behaves like ros::Time
// (the FA-Harris detector only calls e.ts.toSec()).
#pragma once
#include <cstdint>
#include <vector>
namespace dvs_msgs {
struct Time {
  double s = 0.0;
  double toSec() const { return s; }
};
struct Event {
  uint16_t x;
  uint16_t y;
  Time ts;
  uint8_t polarity;
};
struct EventArray {
  uint32_t width = 0, height = 0;
  std::vector<Event> events;
};
}
