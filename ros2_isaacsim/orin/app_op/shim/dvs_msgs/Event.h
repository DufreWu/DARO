// Build shim with the layout of dvs_msgs/Event (x, y, ts, polarity).
#pragma once
#include <cstdint>
namespace dvs_msgs {
struct Event {
  uint16_t x;
  uint16_t y;
  struct { uint32_t sec; uint32_t nsec; } ts;
  uint8_t polarity;
};
}
