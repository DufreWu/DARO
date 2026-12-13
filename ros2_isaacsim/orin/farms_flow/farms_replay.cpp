// Offline replay harness for FARMS event-based optical flow (Akolkar, Ieng, Benosman, IEEE TPAMI
// 2020; github.com/himstien/aperture-robust-multiscale-optical-flow @ 65e8676), a per-event
// CPU optical-flow application: local plane fitting (computeLocalFlow) followed by multi-scale
// aperture-robust pooling (computeTrueFlow), for every event.
//
// FarmsFlow::process_event() is the loop body of vFlowManager::runFileCopy() (the upstream
// "batch" mode, --SERIAL 0), statement for statement; only the source of x, y, t, p (a replayed
// event instead of the text file) and the output sink (per-batch counters instead of 11 vectors
// written to a text file) differ. The upstream default "serial" mode run() differs only in
// copying the whole W x H surface into cSurf for every event (cSurf = surfaceOfL; the plane fit
// reads a 5x5 neighbourhood of it, so the result is identical) and in printing two timing lines
// to stdout per event; it is measured separately with --serial-copy for reference.
// Sensor: the recordings are 346x260; the vFlowManager is built square (346x346) because
// computeTrueFlow() bounds the y index of its pooling windows by width-1 (upstream bug), which
// with a 346x260 matrix reads past the last row. The visited cells are the same either way.
//
// Input: DAROEV2 batch file of orin/profile_orin.py export --with-ts. Timestamps are converted
// to unsigned microseconds relative to the first replayed event (as runFileCopy does with t0).
// Protocol and outputs as app_op_replay / fa_harris_replay (READY / GO / JSON / EXIT), so
// profile_orin.py drives it unchanged; the flow time is reported as busy_of_s.
//
//   farms_replay --input rec_ts.bin --first 100 --count 60 --mode capacity
//   farms_replay --input rec_ts.bin --first 100 --count 60 --mode paced --rate 25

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

#include <cmath>

#include "vFlow.h"

struct Ev { int x, y, p; unsigned int t; };

struct BatchOut {
  long local = 0, pooled = 0;                     // events with a valid local flow / pooled flow
  double sum_vx = 0, sum_vy = 0, sum_len = 0;     // local flow (px/s), summed over valid events
  double sum_tvx = 0, sum_tvy = 0, sum_tlen = 0;  // pooled ("true") flow
};

// Loop body of vFlowManager::runFileCopy(), unchanged except for input and output (see top).
struct FarmsFlow {
  vFlowManager m;
  FILE* dump = nullptr;
  Event cur;
  bool serial_copy;
  FarmsFlow(int w, int h, int filter, int min_evts, bool sc)
      : m(h, w, filter, min_evts, ""), cur(0, 0, 0, 0), serial_copy(sc) {}
  void process_event(const Ev& e, BatchOut& o) {
    int x = e.x, y = e.y, pol = e.p;
    unsigned int time_ = e.t;
    if (pol < 0) pol = 0;
    cur.setX(x); cur.setY(y); cur.setStamp(time_); cur.setPolarity(pol);
    m.lastEvent = cur;
    m.lastEventTime[x][y] = time_;
    if (serial_copy) {                       // run(): no cSurf[x][y] update, full copy instead
      m.surfaceOnL[x][y] = cur;
      m.surfaceOfL[x][y] = cur;
      m.cSurf = m.surfaceOfL;
    } else {
      m.cSurf[x][y] = cur;
      m.surfaceOnL[x][y] = cur;
      m.surfaceOfL[x][y] = cur;
    }
    FlowEvent ofe = m.computeLocalFlow();
    if (!std::isnan(abs(ofe.getVx())) && !std::isnan(abs(ofe.getVy())) && ofe.getVx() != 0 &&
        ofe.getVy() != 0) {
      double length = sqrt((ofe.getVx() * ofe.getVx() + ofe.getVy() * ofe.getVy()));
      double theta = atan2(ofe.getVy(), ofe.getVx());
      m.flowSurfaceLengthOn[x][y] = length;
      m.flowSurfaceThetaOn[x][y] = theta;
      m.flowSurfaceLengthOf[x][y] = length;
      m.flowSurfaceThetaOf[x][y] = theta;
      m.flowSurfaceVx[x][y] = ofe.getVx();
      m.flowSurfaceVy[x][y] = ofe.getVy();
      FlowEvent trueFlow = m.computeTrueFlow(x, y, time_, pol);
      double trueLength = sqrt(trueFlow.getVy() * trueFlow.getVy() + trueFlow.getVx() * trueFlow.getVx());
      if (dump) std::fprintf(dump, "%d,%d,%d,%u,%.6g,%.6g,%.6g,%.6g\n", x, y, pol, time_, ofe.getVx(),
                             ofe.getVy(), trueFlow.getVx(), trueFlow.getVy());
      ++o.local;
      o.sum_vx += ofe.getVx(); o.sum_vy += ofe.getVy(); o.sum_len += length;
      if (trueLength > 0) {
        ++o.pooled;
        o.sum_tvx += trueFlow.getVx(); o.sum_tvy += trueFlow.getVy(); o.sum_tlen += trueLength;
      }
    } else {
      m.flowSurfaceLengthOn[x][y] = 0;
      m.flowSurfaceThetaOn[x][y] = 0;
      m.flowSurfaceLengthOf[x][y] = 0;
      m.flowSurfaceThetaOf[x][y] = 0;
    }
    m.lastEventTime[x][y] = time_;
    m.eventsComputed++;
    m.numEvents = m.eventsComputed;
  }
};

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
  int first = 0, count = -1, warmup = 5, queue = 10000, filter = 3, min_evts = 5;
  bool serial_copy = false;
  std::string dump;   // per-event local + pooled flow of the timed batches (validation only)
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
    else if (k == "--filter") a.filter = std::atoi(val().c_str());     // upstream default 3
    else if (k == "--min-evts") a.min_evts = std::atoi(val().c_str()); // upstream default 5
    else if (k == "--serial-copy") a.serial_copy = true;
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
  const double t0 = ts.empty() ? 0.0 : ts[0];
  std::vector<std::vector<Ev>> batches(nb);
  for (int k = 0; k < nb; ++k) {
    int b = w0 + k;
    auto& v = batches[k];
    v.resize(counts[b]);
    for (uint32_t e = 0; e < counts[b]; ++e) {
      const uint64_t j = off[b] - e0 + e;
      v[e].x = xs[j];
      v[e].y = ys[j];
      v[e].p = ps[j] > 0 ? 1 : 0;
      v[e].t = (unsigned int)std::llround((ts[j] - t0) * 1e6);
    }
  }
  std::vector<uint16_t>().swap(xs);
  std::vector<uint16_t>().swap(ys);
  std::vector<int8_t>().swap(ps);
  std::vector<double>().swap(ts);

  const int side = int(std::max(width, height));
  FarmsFlow det(side, side, a.filter, a.min_evts, a.serial_copy);
  auto process = [&](const std::vector<Ev>& ev, BatchOut& o) {
    for (const auto& e : ev) det.process_event(e, o);
  };
  { BatchOut tmp; for (int k = 0; k < first - w0; ++k) process(batches[k], tmp); }   // warm-up

  std::vector<double> t_rel(count, -1), t_beg(count, -1), t_end(count, -1);
  std::vector<BatchOut> outs(count);
  double busy = 0;
  Fifo q(size_t(std::max(1, a.queue)));
  const int off_b = first - w0;

  if (!a.dump.empty()) {
    det.dump = std::fopen(a.dump.c_str(), "w");
    std::fprintf(det.dump, "x,y,p,t_us,vx,vy,tvx,tvy\n");
  }
  std::printf("READY\n");
  std::fflush(stdout);
  std::string line;
  std::getline(std::cin, line);

  std::thread worker([&] {
    int k;
    while (q.pop(&k)) {
      double t0 = now_s();
      process(batches[off_b + k], outs[k]);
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
  if (det.dump) std::fclose(det.dump);

  int done = 0, on_time = 0;
  long n_events = 0;
  BatchOut tot;
  double first_out = 1e300, last_out = -1e300, lat_sum = 0, lat_max = 0;
  const double window = t_feed_end - t_run0 + 1.0 / a.rate;
  for (int k = 0; k < count; ++k) {
    n_events += long(batches[off_b + k].size());
    if (t_end[k] < 0) continue;
    ++done;
    const BatchOut& o = outs[k];
    tot.local += o.local; tot.pooled += o.pooled;
    tot.sum_vx += o.sum_vx; tot.sum_vy += o.sum_vy; tot.sum_len += o.sum_len;
    tot.sum_tvx += o.sum_tvx; tot.sum_tvy += o.sum_tvy; tot.sum_tlen += o.sum_tlen;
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
    c << "batch,n_events,local,pooled,mean_vx,mean_vy,mean_len,mean_tvx,mean_tvy,mean_tlen,t_release,beg,end\n";
    c.precision(9);
    for (int k = 0; k < count; ++k) {
      const BatchOut& o = outs[k];
      const double nl = o.local ? double(o.local) : 1.0, np = o.pooled ? double(o.pooled) : 1.0;
      c << first + k << "," << batches[off_b + k].size() << "," << o.local << "," << o.pooled << ","
        << o.sum_vx / nl << "," << o.sum_vy / nl << "," << o.sum_len / nl << "," << o.sum_tvx / np
        << "," << o.sum_tvy / np << "," << o.sum_tlen / np << "," << std::fixed
        << t_rel[k] - t_run0 << "," << t_beg[k] - t_run0 << "," << t_end[k] - t_run0 << "\n";
    }
  }
  std::printf(
      "{\"n\": %d, \"done\": %d, \"wall_s\": %.6f, \"feed_s\": %.6f, \"throughput_bps\": %.6f,"
      " \"on_time\": %d, \"latency_mean_s\": %.6f, \"latency_max_s\": %.6f,"
      " \"busy_edges_s\": 0, \"busy_df_s\": 0, \"busy_ds_s\": 0, \"busy_of_s\": %.6f,"
      " \"events\": %ld, \"flow_local\": %ld, \"flow_pooled\": %ld, \"us_per_event\": %.6f,"
      " \"mean_len\": %.3f, \"mean_tlen\": %.3f, \"serial_copy\": %d,"
      " \"of\": \"farms\", \"mode\": \"%s\"}\n",
      count, done, t_run1 - t_run0, t_feed_end - t_run0, thr, on_time, done ? lat_sum / done : 0.0,
      lat_max, busy, n_events, tot.local, tot.pooled,
      n_events ? 1e6 * busy / double(n_events) : 0.0, tot.local ? tot.sum_len / tot.local : 0.0,
      tot.pooled ? tot.sum_tlen / tot.pooled : 0.0, int(a.serial_copy), a.mode.c_str());
  std::fflush(stdout);
  std::getline(std::cin, line);
  return 0;
}
