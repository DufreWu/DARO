// Offline replay harness for the Arc* event-corner detector (Alzugaray & Chli, IEEE RA-L 2018;
// github.com/ialzugaray/arc_star_ros @ 9352d4e, MIT), CPU only.
//
// Per event: acd::ArcStarDetector::isCorner(t, x, y, p), exactly the call of the upstream ROS
// node (arc_star_ros.cc) and of its stand-alone app; the detector is unmodified apart from the
// sensor size (346x260 instead of the hard-coded DAVIS240). One worker thread (one ROS callback)
// fed by a FIFO queue, one batch = one event message.
//
// Input: DAROEV2 batch file of orin/profile_orin.py export --with-ts (per-event timestamps, s).
// Protocol and outputs as app_op_replay / fa_harris_replay (READY / GO / JSON / EXIT), so
// profile_orin.py drives it unchanged; the detector time is reported as busy_of_s, corners as
// "corners". --dump writes the corner events of the timed batches (output validation only).
//
//   arc_star_replay --input rec_ts.bin --first 100 --count 60 --mode capacity
//   arc_star_replay --input rec_ts.bin --first 100 --count 60 --mode paced --rate 25

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "acd/arc_star_detector.h"

struct Ev { double t; int x, y; bool p; };

using Clock = std::chrono::steady_clock;
static double now_s() {
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

class Fifo {
 public:
  explicit Fifo(size_t cap) : cap_(cap) {}
  void push(int v) {
    std::unique_lock<std::mutex> l(m_);
    cv_.wait(l, [&] { return q_.size() < cap_; });
    q_.push_back(v);
    cv_.notify_all();
  }
  bool pop(int* v) {
    std::unique_lock<std::mutex> l(m_);
    cv_.wait(l, [&] { return !q_.empty() || closed_; });
    if (q_.empty()) return false;
    *v = q_.front();
    q_.pop_front();
    cv_.notify_all();
    return true;
  }
  void close() {
    std::lock_guard<std::mutex> l(m_);
    closed_ = true;
    cv_.notify_all();
  }

 private:
  size_t cap_;
  std::deque<int> q_;
  bool closed_ = false;
  std::mutex m_;
  std::condition_variable cv_;
};

struct Args {
  std::string input, csv, mode = "capacity", of = "cpu";
  int first = 0, count = -1, warmup = 5, queue = 10000;
  std::string dump;
  double rate = 25.0;
};

static Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (k == "--input") a.input = val();
    else if (k == "--csv") a.csv = val();
    else if (k == "--mode") a.mode = val();
    else if (k == "--of") a.of = val();               // accepted for driver compatibility
    else if (k == "--first") a.first = std::atoi(val().c_str());
    else if (k == "--count") a.count = std::atoi(val().c_str());
    else if (k == "--warmup") a.warmup = std::atoi(val().c_str());
    else if (k == "--queue") a.queue = std::atoi(val().c_str());
    else if (k == "--rate") a.rate = std::atof(val().c_str());
    else if (k == "--dump") a.dump = val();
    else { std::fprintf(stderr, "unknown argument %s\n", k.c_str()); std::exit(2); }
  }
  if (a.input.empty()) { std::fprintf(stderr, "--input required\n"); std::exit(2); }
  return a;
}

int main(int argc, char** argv) {
  Args a = parse(argc, argv);
  // ---- input: magic, w, h, n, counts[n], t_start[n], x[], y[], p[], t[] (float64) ----
  std::ifstream f(a.input, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", a.input.c_str()); return 2; }
  char magic[8];
  f.read(magic, 8);
  if (std::memcmp(magic, "DAROEV2", 7) != 0) {
    std::fprintf(stderr, "needs a DAROEV2 file (export --with-ts)\n");
    return 2;
  }
  uint32_t width, height, n;
  f.read(reinterpret_cast<char*>(&width), 4);
  f.read(reinterpret_cast<char*>(&height), 4);
  f.read(reinterpret_cast<char*>(&n), 4);
  std::vector<uint32_t> counts(n);
  std::vector<double> tstart(n);
  f.read(reinterpret_cast<char*>(counts.data()), 4 * n);
  f.read(reinterpret_cast<char*>(tstart.data()), 8 * n);
  std::vector<uint64_t> off(n + 1, 0);
  for (uint32_t k = 0; k < n; ++k) off[k + 1] = off[k] + counts[k];
  const uint64_t total = off[n];
  int first = std::max(0, a.first);
  int count = a.count < 0 ? int(n) - first : std::min(a.count, int(n) - first);
  if (count <= 0) { std::fprintf(stderr, "empty selection\n"); return 2; }
  // warm-up batches precede the timed window (they build the surface of active events)
  const int w0 = std::max(0, first - a.warmup);
  const uint64_t e0 = off[w0], ne = off[first + count] - e0;
  const std::streamoff base = std::streamoff(8 + 12 + 4 * uint64_t(n) + 8 * uint64_t(n));
  std::vector<uint16_t> xs(ne), ys(ne);
  std::vector<int8_t> ps(ne);
  std::vector<double> ts(ne);
  f.seekg(base + std::streamoff(2 * e0));
  f.read(reinterpret_cast<char*>(xs.data()), 2 * ne);
  f.seekg(base + std::streamoff(2 * total + 2 * e0));
  f.read(reinterpret_cast<char*>(ys.data()), 2 * ne);
  f.seekg(base + std::streamoff(4 * total + e0));
  f.read(reinterpret_cast<char*>(ps.data()), ne);
  f.seekg(base + std::streamoff(5 * total + 8 * e0));
  f.read(reinterpret_cast<char*>(ts.data()), 8 * ne);
  if (!f) { std::fprintf(stderr, "truncated input\n"); return 2; }

  const int nb = first + count - w0;
  std::vector<std::vector<Ev>> batches(nb);
  for (int k = 0; k < nb; ++k) {
    int b = w0 + k;
    auto& v = batches[k];
    v.resize(counts[b]);
    for (uint32_t e = 0; e < counts[b]; ++e) {
      const uint64_t j = off[b] - e0 + e;
      v[e].x = xs[j];
      v[e].y = ys[j];
      v[e].t = ts[j];
      v[e].p = ps[j] > 0;
    }
  }
  std::vector<uint16_t>().swap(xs);
  std::vector<uint16_t>().swap(ys);
  std::vector<int8_t>().swap(ps);
  std::vector<double>().swap(ts);

  acd::ArcStarDetector det;
  FILE* dump = nullptr;
  auto process = [&](const std::vector<Ev>& ev) {
    int c = 0;
    for (const auto& e : ev)
      if (det.isCorner(e.t, e.x, e.y, e.p)) {
        ++c;
        if (dump) std::fprintf(dump, "%.9f,%d,%d,%d\n", e.t, e.x, e.y, int(e.p));
      }
    return c;
  };
  for (int k = 0; k < first - w0; ++k) process(batches[k]);        // warm-up, not timed

  std::vector<double> t_rel(count, -1), t_beg(count, -1), t_end(count, -1);
  std::vector<int> corners(count, 0);
  double busy = 0;
  Fifo q(size_t(std::max(1, a.queue)));
  const int off_b = first - w0;

  if (!a.dump.empty()) {
    dump = std::fopen(a.dump.c_str(), "w");
    std::fprintf(dump, "t,x,y,p\n");
  }
  std::printf("READY\n");
  std::fflush(stdout);
  std::string line;
  std::getline(std::cin, line);

  std::thread worker([&] {
    int k;
    while (q.pop(&k)) {
      double t0 = now_s();
      corners[k] = process(batches[off_b + k]);
      double t1 = now_s();
      t_beg[k] = t0; t_end[k] = t1; busy += t1 - t0;
    }
  });
  const double t_run0 = now_s();
  if (a.mode == "paced") {
    const double period = 1.0 / a.rate;
    double t_next = t_run0;
    for (int k = 0; k < count; ++k) {
      double t = now_s();
      if (t_next > t) std::this_thread::sleep_for(std::chrono::duration<double>(t_next - t));
      t_rel[k] = now_s();
      q.push(k);
      t_next += period;
    }
  } else {
    for (int k = 0; k < count; ++k) {
      q.push(k);
      t_rel[k] = now_s();
    }
  }
  const double t_feed_end = now_s();
  q.close();
  worker.join();
  const double t_run1 = now_s();
  if (dump) std::fclose(dump);

  int done = 0, on_time = 0;
  long n_corners = 0, n_events = 0;
  double first_out = 1e300, last_out = -1e300, lat_sum = 0, lat_max = 0;
  const double window = t_feed_end - t_run0 + 1.0 / a.rate;
  for (int k = 0; k < count; ++k) {
    n_events += long(batches[off_b + k].size());
    if (t_end[k] < 0) continue;
    ++done;
    n_corners += corners[k];
    first_out = std::min(first_out, t_end[k]);
    last_out = std::max(last_out, t_end[k]);
    double lat = t_end[k] - t_rel[k];
    lat_sum += lat;
    lat_max = std::max(lat_max, lat);
    if (t_end[k] - t_run0 <= window) ++on_time;
  }
  double thr = (done > 1 && last_out > first_out) ? (done - 1) / (last_out - first_out) : 0.0;
  if (!a.csv.empty()) {
    std::ofstream c(a.csv);
    c << "batch,n_events,corners,t_release,beg,end\n";
    c.precision(9);
    for (int k = 0; k < count; ++k)
      c << first + k << "," << batches[off_b + k].size() << "," << corners[k] << "," << std::fixed
        << t_rel[k] - t_run0 << "," << t_beg[k] - t_run0 << "," << t_end[k] - t_run0 << "\n";
  }
  std::printf(
      "{\"n\": %d, \"done\": %d, \"wall_s\": %.6f, \"feed_s\": %.6f, \"throughput_bps\": %.6f,"
      " \"on_time\": %d, \"latency_mean_s\": %.6f, \"latency_max_s\": %.6f,"
      " \"busy_edges_s\": 0, \"busy_df_s\": 0, \"busy_ds_s\": 0, \"busy_of_s\": %.6f,"
      " \"events\": %ld, \"corners\": %ld, \"us_per_event\": %.6f,"
      " \"of\": \"arc_star\", \"mode\": \"%s\"}\n",
      count, done, t_run1 - t_run0, t_feed_end - t_run0, thr, on_time, done ? lat_sum / done : 0.0,
      lat_max, busy, n_events, n_corners, n_events ? 1e6 * busy / double(n_events) : 0.0,
      a.mode.c_str());
  std::fflush(stdout);
  std::getline(std::cin, line);
  return 0;
}
