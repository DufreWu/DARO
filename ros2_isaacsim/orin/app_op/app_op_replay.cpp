// Offline replay harness for APP-OP (event-based optical flow, Brebion et al. 2022).
//
// The four processing stages are the ORIGINAL, unmodified CPU functions of the rover's
// perception packages (copied at build time by build.sh from catkin_ws_chen):
//   edges            evts_to_edge_image_cpu      (chen_appl_edge_image)
//   denoising/fill   denoising_filling_cpu(1, 4) (chen_appl_denoising_filling)
//   distance surface distance_surface_cpu("exponential")   (chen_appl_distance_surface)
//   optical flow     optical_flow_cpu (Farneback) or optical_flow_gpu (flowfilter)
// Parameters are those of the davis346 launch files. Only the ROS transport is replaced:
// each stage runs in its own thread (one ROS node each on the robot) connected by FIFO
// queues (queues_size 10000 in the launch files), chained edges -> DF -> DS -> OF as in
// Brebion's pipeline.
//
// Input: binary batch file written by orin/profile_orin.py --export.
// Protocol: load + warm-up, print "READY", wait for one line on stdin, run, print one
// JSON summary line, wait for one more line (the driver reads the process CPU time);
// per-batch timing goes to --csv.
//
//   app_op_replay --input rec.bin --first 100 --count 100 --mode capacity --csv b.csv
//   app_op_replay --input rec.bin --first 100 --count 100 --mode paced --rate 25 --csv b.csv

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core/core.hpp>

#include "edge_image/edges_cpu.hpp"
#include "denoising_filling/denoising_filling_cpu.hpp"
#include "distance_surface/distance_surface_cpu.hpp"
#include "optical_flow/optical_flow_cpu.hpp"
#ifdef APP_OP_WITH_GPU
#include "optical_flow/optical_flow_gpu.hpp"
#endif

using Clock = std::chrono::steady_clock;
static double now_s() {
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

struct Item {
  int idx;
  cv::Mat img;
};

template <typename T>
class Fifo {
 public:
  explicit Fifo(size_t cap) : cap_(cap) {}
  void push(T v) {
    std::unique_lock<std::mutex> l(m_);
    not_full_.wait(l, [&] { return q_.size() < cap_; });
    q_.push_back(std::move(v));
    not_empty_.notify_one();
  }
  bool pop(T* v) {
    std::unique_lock<std::mutex> l(m_);
    not_empty_.wait(l, [&] { return !q_.empty() || closed_; });
    if (q_.empty()) return false;
    *v = std::move(q_.front());
    q_.pop_front();
    not_full_.notify_one();
    return true;
  }
  void close() {
    std::lock_guard<std::mutex> l(m_);
    closed_ = true;
    not_empty_.notify_all();
  }

 private:
  size_t cap_;
  bool closed_ = false;
  std::deque<T> q_;
  std::mutex m_;
  std::condition_variable not_empty_, not_full_;
};

struct Args {
  std::string input, csv, mode = "capacity", of = "cpu";
  int first = 0, count = -1, warmup = 5, queue = 10000;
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
    else if (k == "--of") a.of = val();
    else if (k == "--first") a.first = std::atoi(val().c_str());
    else if (k == "--count") a.count = std::atoi(val().c_str());
    else if (k == "--warmup") a.warmup = std::atoi(val().c_str());
    else if (k == "--queue") a.queue = std::atoi(val().c_str());
    else if (k == "--rate") a.rate = std::atof(val().c_str());
    else { std::fprintf(stderr, "unknown argument %s\n", k.c_str()); std::exit(2); }
  }
  if (a.input.empty()) { std::fprintf(stderr, "--input required\n"); std::exit(2); }
  return a;
}

int main(int argc, char** argv) {
  Args a = parse(argc, argv);

  // ---- input: magic, width, height, n, counts[n], t_start[n], x[], y[], p[] ----
  std::ifstream f(a.input, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", a.input.c_str()); return 2; }
  char magic[8];
  f.read(magic, 8);
  if (std::memcmp(magic, "DAROEV1", 7) != 0) { std::fprintf(stderr, "bad magic\n"); return 2; }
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

  // read only the selected batches: x[], y[], p[] are stored as three contiguous arrays
  const std::streamoff base = std::streamoff(8 + 12 + 4 * uint64_t(n) + 8 * uint64_t(n));
  const uint64_t e0 = off[first], ne = off[first + count] - e0;
  std::vector<uint16_t> xs(ne), ys(ne);
  std::vector<int8_t> ps(ne);
  f.seekg(base + std::streamoff(2 * e0));
  f.read(reinterpret_cast<char*>(xs.data()), 2 * ne);
  f.seekg(base + std::streamoff(2 * total + 2 * e0));
  f.read(reinterpret_cast<char*>(ys.data()), 2 * ne);
  f.seekg(base + std::streamoff(4 * total + e0));
  f.read(reinterpret_cast<char*>(ps.data()), ne);
  if (!f) { std::fprintf(stderr, "truncated input\n"); return 2; }

  // events as dvs_msgs::Event vectors (the stage-1 input type of the original node)
  std::vector<std::vector<dvs_msgs::Event>> batches(count);
  for (int k = 0; k < count; ++k) {
    int b = first + k;
    auto& v = batches[k];
    v.resize(counts[b]);
    for (uint32_t e = 0; e < counts[b]; ++e) {
      const uint64_t j = off[b] - e0 + e;
      v[e].x = xs[j];
      v[e].y = ys[j];
      v[e].ts = {0, 0};
      v[e].polarity = ps[j] > 0;
    }
  }
  xs.clear(); ys.clear(); ps.clear();
  xs.shrink_to_fit(); ys.shrink_to_fit(); ps.shrink_to_fit();

  const int H = int(height), W = int(width);
  const cv::Mat no_undistort;
  const std::vector<float> gammas = {50.f, 250.f, 500.f};        // launch file values
  const std::vector<int> smooth_iterations = {50, 25, 5};
  const int pyr_levels = 3;
  const float max_flow = 15.f;
  const bool gpu_of = (a.of == "gpu");
#ifndef APP_OP_WITH_GPU
  if (gpu_of) { std::fprintf(stderr, "built without flowfilter (GPU optical flow)\n"); return 2; }
#endif

  auto st_edges = [&](const std::vector<dvs_msgs::Event>& ev) {
    cv::Mat img;
    evts_to_edge_image_cpu(ev, &img, H, W, no_undistort);
    return img;
  };
  auto st_df = [&](const cv::Mat& e) { return denoising_filling_cpu(e, 1, 4); };
  auto st_ds = [&](const cv::Mat& e) { return distance_surface_cpu(e, "exponential"); };
  auto st_of = [&](cv::Mat& d) -> cv::Mat {
#ifdef APP_OP_WITH_GPU
    if (gpu_of) return optical_flow_gpu(d, pyr_levels, max_flow, gammas, smooth_iterations);
#endif
    return optical_flow_cpu(d, pyr_levels, max_flow, gammas, smooth_iterations);
  };

  // warm-up (not timed): first batches through all stages, initialises OF state / GPU
  for (int k = 0; k < std::min(a.warmup, count); ++k) {
    cv::Mat e = st_edges(batches[k]);
    if (e.empty()) continue;
    cv::Mat d = st_ds(st_df(e));
    st_of(d);
  }

  // per-batch timestamps: release, stage start/end x4
  const int NS = 4;
  std::vector<double> t_rel(count, -1), t_beg(count * NS, -1), t_end(count * NS, -1);
  std::vector<double> busy(NS, 0.0);
  std::vector<std::unique_ptr<Fifo<Item>>> qs;
  for (int s = 0; s < NS + 1; ++s) qs.emplace_back(new Fifo<Item>(size_t(std::max(1, a.queue))));
  Fifo<int> qin(size_t(std::max(1, a.queue)));

  std::printf("READY\n");
  std::fflush(stdout);
  std::string line;
  std::getline(std::cin, line);

  std::vector<std::thread> th;
  // stage 0: events -> edge image
  th.emplace_back([&] {
    int k;
    while (qin.pop(&k)) {
      double t0 = now_s();
      cv::Mat e = st_edges(batches[k]);
      double t1 = now_s();
      t_beg[k * NS + 0] = t0; t_end[k * NS + 0] = t1; busy[0] += t1 - t0;
      if (!e.empty()) qs[1]->push(Item{k, e});         // empty batch: nothing published
    }
    qs[1]->close();
  });
  // stages 1..3
  for (int s = 1; s < NS; ++s) {
    th.emplace_back([&, s] {
      Item it;
      while (qs[s]->pop(&it)) {
        double t0 = now_s();
        cv::Mat out;
        if (s == 1) out = st_df(it.img);
        else if (s == 2) out = st_ds(it.img);
        else out = st_of(it.img);
        double t1 = now_s();
        t_beg[it.idx * NS + s] = t0; t_end[it.idx * NS + s] = t1; busy[s] += t1 - t0;
        if (s + 1 < NS) qs[s + 1]->push(Item{it.idx, out});
      }
      if (s + 1 < NS) qs[s + 1]->close();
    });
  }

  const double t_run0 = now_s();
  if (a.mode == "paced") {
    const double period = 1.0 / a.rate;
    double t_next = t_run0;
    for (int k = 0; k < count; ++k) {
      double t = now_s();
      if (t_next > t) std::this_thread::sleep_for(std::chrono::duration<double>(t_next - t));
      t_rel[k] = now_s();
      qin.push(k);
      t_next += period;
    }
  } else {
    for (int k = 0; k < count; ++k) {
      qin.push(k);                     // blocks only if the stage-0 queue is full
      t_rel[k] = now_s();
    }
  }
  const double t_feed_end = now_s();
  qin.close();
  for (auto& t : th) t.join();
  const double t_run1 = now_s();

  // ---- outputs ----
  int done = 0;
  double first_out = 1e300, last_out = -1e300, lat_sum = 0, lat_max = 0;
  std::vector<double> outs;
  for (int k = 0; k < count; ++k) {
    double to = t_end[k * NS + NS - 1];
    if (to < 0) continue;
    ++done;
    outs.push_back(to);
    first_out = std::min(first_out, to);
    last_out = std::max(last_out, to);
    double lat = to - t_rel[k];
    lat_sum += lat;
    lat_max = std::max(lat_max, lat);
  }
  // steady output rate: (done - 1) / (last - first output)
  double thr = (done > 1 && last_out > first_out) ? (done - 1) / (last_out - first_out) : 0.0;
  // paced: batches finished within the release window (+ one period) per second of input
  int on_time = 0;
  double window = t_feed_end - t_run0 + 1.0 / a.rate;
  for (double to : outs) if (to - t_run0 <= window) ++on_time;

  if (!a.csv.empty()) {
    std::ofstream c(a.csv);
    c << "batch,n_events,t_release";
    const char* names[NS] = {"edges", "df", "ds", "of"};
    for (int s = 0; s < NS; ++s) c << ",beg_" << names[s] << ",end_" << names[s];
    c << "\n";
    c.precision(9);
    for (int k = 0; k < count; ++k) {
      c << first + k << "," << batches[k].size() << "," << std::fixed << t_rel[k] - t_run0;
      for (int s = 0; s < NS; ++s) {
        double b = t_beg[k * NS + s], e = t_end[k * NS + s];
        c << "," << (b < 0 ? -1.0 : b - t_run0) << "," << (e < 0 ? -1.0 : e - t_run0);
      }
      c << "\n";
    }
  }
  std::printf(
      "{\"n\": %d, \"done\": %d, \"wall_s\": %.6f, \"feed_s\": %.6f, \"throughput_bps\": %.6f,"
      " \"on_time\": %d, \"latency_mean_s\": %.6f, \"latency_max_s\": %.6f,"
      " \"busy_edges_s\": %.6f, \"busy_df_s\": %.6f, \"busy_ds_s\": %.6f, \"busy_of_s\": %.6f,"
      " \"of\": \"%s\", \"mode\": \"%s\"}\n",
      count, done, t_run1 - t_run0, t_feed_end - t_run0, thr, on_time,
      done ? lat_sum / done : 0.0, lat_max, busy[0], busy[1], busy[2], busy[3], a.of.c_str(),
      a.mode.c_str());
  std::fflush(stdout);
  std::getline(std::cin, line);        // driver reads /proc/<pid>/stat, then releases us
  return 0;
}
