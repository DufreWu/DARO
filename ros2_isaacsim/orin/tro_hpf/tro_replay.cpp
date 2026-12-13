// Offline replay of TRO APP-1 (event-based image reconstruction, Scheerlinck et al. ACCV 2018,
// TRO ref. [23]): upstream pure_event_reconstruction::High_pass_filter (commit 49c2244, unchanged,
// launch defaults of no_popup.launch: publish_framerate 60 Hz; .cfg defaults), driven with the
// TRO application model (Shahsavari et al., T-RO 2025, Sec. II-A and IV-B):
//   * the camera driver packs events into batches at a fixed rate R (default 30 batch/s): the
//     recording's events are RE-BATCHED by their own timestamps into windows of 1/R s (no event
//     is removed or duplicated);
//   * the application reads batches from an input buffer of size 1: a new batch overwrites a
//     waiting one (the oldest is deleted) -> batches are skipped when the application is slower
//     than R; the application loop runs race-to-idle;
//   * throughput = batches processed per second; PLPT = 75th percentile (Q3) of the per-batch
//     processing times over 1 s windows (the 85th percentile of the TRO-lineage monitor code is
//     reported too).
// Modes: capacity (all batches back-to-back, no skipping) and paced (the TRO mechanism above).
// Protocol as the other replay harnesses (READY / GO / JSON / EXIT) so profile_orin.py drives
// it; --rate is R. The core time is reported as busy_of_s.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include "pure_event_reconstruction/pure_event_reconstruction.h"

// utils.cpp (rosbag helpers) is not built; fullpath() is only reached when images are saved to
// disk (save_dir parameter), which the replay never sets.
namespace pure_event_reconstruction { namespace utils {
std::string fullpath(const std::string, const std::string path) { return path; }
} }

using Clock = std::chrono::steady_clock;
static double now_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

struct Args {
  std::string input, csv, mode = "capacity", of = "cpu", image;
  int first = 0, count = -1, warmup = 5;
  double rate = 30.0, framerate = 60.0;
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
    else if (k == "--rate") a.rate = std::atof(val().c_str());
    else if (k == "--queue") val();
    else if (k == "--publish-framerate") a.framerate = std::atof(val().c_str());
    else if (k == "--image") a.image = val();       // write the last published intensity image
    else { std::fprintf(stderr, "unknown argument %s\n", k.c_str()); std::exit(2); }
  }
  if (a.input.empty()) { std::fprintf(stderr, "--input required\n"); std::exit(2); }
  return a;
}

static double quantile(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, size_t(q * v.size()))];
}

int main(int argc, char** argv) {
  Args a = parse(argc, argv);
  std::ifstream f(a.input, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", a.input.c_str()); return 2; }
  char magic[8];
  f.read(magic, 8);
  if (std::memcmp(magic, "DAROEV2", 7) != 0) { std::fprintf(stderr, "needs DAROEV2\n"); return 2; }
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
  const int first = std::max(0, a.first);
  const int count = a.count < 0 ? int(n) - first : std::min(a.count, int(n) - first);
  if (count <= 0) { std::fprintf(stderr, "empty selection\n"); return 2; }
  const int w0 = std::max(0, first - a.warmup);
  const uint64_t e0 = off[w0], ne = off[first + count] - e0;
  const std::streamoff base = std::streamoff(8 + 12 + 4 * uint64_t(n) + 8 * uint64_t(n));
  std::vector<uint16_t> xs(ne), ys(ne);
  std::vector<int8_t> ps(ne);
  std::vector<double> ts(ne);
  f.seekg(base + std::streamoff(2 * e0)); f.read(reinterpret_cast<char*>(xs.data()), 2 * ne);
  f.seekg(base + std::streamoff(2 * total + 2 * e0)); f.read(reinterpret_cast<char*>(ys.data()), 2 * ne);
  f.seekg(base + std::streamoff(4 * total + e0)); f.read(reinterpret_cast<char*>(ps.data()), ne);
  f.seekg(base + std::streamoff(5 * total + 8 * e0)); f.read(reinterpret_cast<char*>(ts.data()), 8 * ne);
  if (!f) { std::fprintf(stderr, "truncated input\n"); return 2; }

  // re-batch by timestamp into windows of 1/R; the recording batches are contiguous in time
  const double dt = 1.0 / a.rate;
  const double t_w = tstart[w0], t_f = tstart[first];
  const double t_end = tstart[first + count - 1] + (tstart[first + count - 1] - tstart[std::max(first, first + count - 2)]);
  auto make = [&](double t0, double t1) {
    std::vector<dvs_msgs::EventArray::ConstPtr> out;
    const int nb = int((t1 - t0) / dt + 1e-9);
    std::vector<boost::shared_ptr<dvs_msgs::EventArray>> b(nb);
    for (auto& p : b) { p.reset(new dvs_msgs::EventArray); p->width = width; p->height = height; }
    for (uint64_t j = 0; j < ne; ++j) {
      if (ts[j] < t0) continue;
      const int k = int((ts[j] - t0) / dt);
      if (k >= nb) continue;
      dvs_msgs::Event e; e.x = xs[j]; e.y = ys[j]; e.ts = ros::Time(ts[j]); e.polarity = ps[j] > 0;
      b[k]->events.push_back(e);
    }
    for (auto& p : b) out.push_back(p);
    return out;
  };
  // timed window: from the first timed recording batch to the end of the last one
  const auto warm = make(t_w, t_f);
  const auto bat = make(t_f, t_end);
  const int nb = int(bat.size());

  ros::NodeHandle::dparams()["publish_framerate"] = a.framerate;   // no_popup.launch default 60
  ros::NodeHandle nh, nhp("~");
  pure_event_reconstruction::High_pass_filter hpf(nh, nhp);
  for (const auto& b : warm) if (!b->events.empty()) hpf.eventsCallback(b);   // warm-up, untimed
  const long pub0 = image_transport::Publisher::count();

  std::vector<double> t_rel(nb, -1), t_beg(nb, -1), t_fin(nb, -1);
  double busy = 0;
  long skipped = 0;
  std::printf("READY\n");
  std::fflush(stdout);
  std::string line;
  std::getline(std::cin, line);
  const double t_run0 = now_s();
  auto process = [&](int k) {
    const double b0 = now_s();
    if (!bat[k]->events.empty()) hpf.eventsCallback(bat[k]);
    const double b1 = now_s();
    t_beg[k] = b0; t_fin[k] = b1; busy += b1 - b0;
  };
  double t_feed_end;
  if (a.mode == "paced") {
    std::mutex m;
    std::condition_variable cv;
    int slot = -1;
    bool closed = false;
    std::thread worker([&] {
      for (;;) {
        int k;
        {
          std::unique_lock<std::mutex> l(m);
          cv.wait(l, [&] { return slot >= 0 || closed; });
          if (slot < 0) return;
          k = slot; slot = -1;
        }
        process(k);
      }
    });
    for (int k = 0; k < nb; ++k) {
      const double tr = t_run0 + k * dt, t = now_s();
      if (tr > t) std::this_thread::sleep_for(std::chrono::duration<double>(tr - t));
      std::lock_guard<std::mutex> l(m);
      t_rel[k] = now_s();
      if (slot >= 0) ++skipped;          // the waiting (older) batch is deleted
      slot = k;
      cv.notify_all();
    }
    t_feed_end = now_s();
    std::this_thread::sleep_for(std::chrono::duration<double>(dt));
    { std::lock_guard<std::mutex> l(m); closed = true; cv.notify_all(); }
    worker.join();
  } else {
    for (int k = 0; k < nb; ++k) { t_rel[k] = now_s(); process(k); }
    t_feed_end = now_s();
  }
  const double t_run1 = now_s();

  int done = 0, on_time = 0;
  long n_events = 0, ev_done = 0;
  double lat_sum = 0, lat_max = 0, first_out = 1e300, last_out = -1e300;
  std::vector<double> pt;
  for (int k = 0; k < nb; ++k) {
    n_events += long(bat[k]->events.size());
    if (t_fin[k] < 0) continue;
    ++done; ev_done += long(bat[k]->events.size());
    pt.push_back(t_fin[k] - t_beg[k]);
    const double lat = t_fin[k] - t_rel[k];
    lat_sum += lat; lat_max = std::max(lat_max, lat);
    if (lat <= dt) ++on_time;
    first_out = std::min(first_out, t_fin[k]); last_out = std::max(last_out, t_fin[k]);
  }
  // throughput: capacity = back-to-back rate; paced = processed batches per second of stream
  const double stream_s = nb * dt;
  const double thr = a.mode == "paced" ? done / stream_s
                   : ((done > 1 && last_out > first_out) ? (done - 1) / (last_out - first_out) : 0.0);
  // PLPT: Q3 of the processing times in each 1 s window (by completion time), median over windows
  std::vector<double> win_q3, win_q85;
  for (double w = 0; w < (t_run1 - t_run0); w += 1.0) {
    std::vector<double> v;
    for (int k = 0; k < nb; ++k)
      if (t_fin[k] >= 0 && t_fin[k] - t_run0 >= w && t_fin[k] - t_run0 < w + 1.0) v.push_back(t_fin[k] - t_beg[k]);
    if (v.size() >= 3) { win_q3.push_back(quantile(v, 0.75)); win_q85.push_back(quantile(v, 0.85)); }
  }
  if (!a.csv.empty()) {
    std::ofstream c(a.csv);
    c << "batch,n_events,t_release,beg,end\n";
    c.precision(9);
    for (int k = 0; k < nb; ++k)
      c << k << "," << bat[k]->events.size() << "," << std::fixed << t_rel[k] - t_run0 << ","
        << (t_beg[k] < 0 ? -1.0 : t_beg[k] - t_run0) << "," << (t_fin[k] < 0 ? -1.0 : t_fin[k] - t_run0) << "\n";
  }
  if (!a.image.empty() && !image_transport::Publisher::last().empty())
    cv::imwrite(a.image, image_transport::Publisher::last());
  std::printf(
      "{\"n\": %d, \"done\": %d, \"wall_s\": %.6f, \"feed_s\": %.6f, \"throughput_bps\": %.6f,"
      " \"on_time\": %d, \"latency_mean_s\": %.6f, \"latency_max_s\": %.6f,"
      " \"busy_edges_s\": 0, \"busy_df_s\": 0, \"busy_ds_s\": 0, \"busy_of_s\": %.6f,"
      " \"events\": %ld, \"events_done\": %ld, \"us_per_event\": %.6f, \"skipped\": %ld,"
      " \"plpt_q3_s\": %.6f, \"plpt_q3_win_med_s\": %.6f, \"plpt_q3_win_max_s\": %.6f,"
      " \"plpt_q85_win_med_s\": %.6f, \"proc_mean_s\": %.6f, \"images\": %ld, \"rate\": %.3f,"
      " \"of\": \"tro_hpf\", \"mode\": \"%s\"}\n",
      nb, done, t_run1 - t_run0, t_feed_end - t_run0, thr, on_time, done ? lat_sum / done : 0.0, lat_max,
      busy, n_events, ev_done, ev_done ? 1e6 * busy / double(ev_done) : 0.0, skipped, quantile(pt, 0.75),
      win_q3.empty() ? 0.0 : quantile(win_q3, 0.5), win_q3.empty() ? 0.0 : *std::max_element(win_q3.begin(), win_q3.end()),
      win_q85.empty() ? 0.0 : quantile(win_q85, 0.5), done ? busy / done : 0.0,
      image_transport::Publisher::count() - pub0, a.rate, a.mode.c_str());
  std::fflush(stdout);
  std::getline(std::cin, line);
  return 0;
}
