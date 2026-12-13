"""In-simulator event camera for daro_sim.py, built on the EVIS core (dvs_gen).

EVIS (https://github.com/.../isaac-sim-event-camera-plugin, MIT) ships an Isaac
Lab DVSCamera sensor and a pure torch core. Isaac Lab is not installed with the
Isaac Sim 6 used here, so this module drives the pure core directly:

* a dedicated render product on the rover camera prim at the DAVIS346
  resolution (346 x 260 by default), separate from the 640 x 480 ROS camera;
* Replicator annotators: ``HdrColor`` (linear radiance, the default event
  source) or ``rgb`` (tone-mapped LDR), plus ``motion_vectors`` and
  ``distance_to_image_plane`` when frame interpolation is enabled;
* ``dvs_gen.BatchedMultiCamProcessor`` (log-intensity threshold model, optional
  v2e/ESIM-style noise) on the GPU;
* optional ``dvs_gen.bidir_warp_gap``: K-1 motion-vector-warped frames between
  two rendered frames, so the event model runs at K x the render rate;
* events grouped in fixed --evis-batch-ms windows (40 ms = 25 batch/s, the DARO
  throughput requirement) with daro_hil.events.Batcher; the events per batch
  are published on ROS 2 and optionally written to HDF5 (EVIS layout).

The EVIS repository is put on sys.path (--evis-path); nothing is installed into
the Isaac Sim Python environment.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EVENT_DTYPE = np.dtype([('t', '<f4'), ('x', '<u2'), ('y', '<u2'), ('p', 'i1')])


def add_evis_args(parser) -> None:
    g = parser.add_argument_group("EVIS event camera")
    g.add_argument("--event-camera", choices=("none", "evis"), default="none",
                   help="Simulate the event camera inside Isaac Sim with EVIS (dvs_gen).")
    g.add_argument("--evis-path", default="~/Documents/Github/isaac-sim-event-camera-plugin",
                   help="Checkout of the EVIS repository (contains dvs_gen/).")
    g.add_argument("--evis-width", type=int, default=346)
    g.add_argument("--evis-height", type=int, default=260)
    g.add_argument("--evis-threshold", type=float, default=0.2, help="Contrast threshold C (log intensity).")
    g.add_argument("--evis-source", choices=("hdr", "ldr"), default="hdr",
                   help="hdr: linear HdrColor radiance (physically meaningful log intensity); ldr: tone-mapped rgb.")
    g.add_argument("--evis-warp", type=int, default=1,
                   help="EXPERIMENTAL, not validated in Isaac Sim 6 (+17-42%% events vs direct 60 Hz "
                        "rendering): K frames fed to the event model per rendered frame; 1 = off.")
    g.add_argument("--evis-every", type=int, default=1,
                   help="Use every n-th simulation frame as an event-camera keyframe (render rate = sim-hz / n).")
    g.add_argument("--evis-noise", action="store_true", help="Enable the EVIS DVS noise model (default parameters).")
    g.add_argument("--evis-max-events", type=int, default=10, help="Max events per pixel per fed frame (0 = no cap).")
    g.add_argument("--evis-no-jitter", action="store_true",
                   help="Stamp all events of a frame at the frame time (default: spread over the frame interval).")
    g.add_argument("--evis-batch-ms", type=float, default=40.0)
    g.add_argument("--evis-aa", default="keep",
                   help="RTX anti-aliasing mode set globally (Off/FXAA/TAA/DLSS/DLAA; 'keep' = unchanged). "
                        "EVIS defaults to Off, but with RayTracedLighting in Isaac Sim 6 Off/FXAA leave the "
                        "per-frame sampling noise in the image (~57-66k noise events per 40 ms at standstill, "
                        "vs ~0.4k with the default DLSS), so the default keeps the renderer setting.")
    g.add_argument("--evis-epb-topic", default="/daro/evis/events_per_batch",
                   help="Float32 events per batch (mean over the last second).")
    g.add_argument("--evis-image-topic", default="/daro/evis/event_image",
                   help="rgb8 event image of each batch (ON red, OFF blue); empty = off.")
    g.add_argument("--evis-out", default="", help="Write all events to this HDF5 file (EVIS layout).")
    g.add_argument("--evis-log", default="", help="CSV of per-batch counts (t_start, n, ON, OFF, speed, ...).")
    g.add_argument("--evis-cal-thresholds", default="",
                   help="Comma-separated extra contrast thresholds evaluated on the SAME rendered frames "
                        "(calibration; counts only, logged as n_C<value> columns).")
    g.add_argument("--evis-seed", type=int, default=0, help="Seed of the event time-jitter RNG.")


class _BatchingRecorder:
    """Duck-typed EVIS recorder: collects (t, x, y, p) on the CPU and batches them."""

    def __init__(self, batch_dt: float, keep_all: bool):
        sys.path.insert(0, str(HERE.parent / "pc"))
        from daro_hil.events import Batcher  # noqa: E402

        self.batcher = Batcher(batch_dt, EVENT_DTYPE)
        self.keep_all = keep_all
        self.chunks: list[tuple[np.ndarray, ...]] = []
        self.pending: list[tuple[np.ndarray, ...]] = []
        self.n_total = 0

    def record(self, camera_name, env_ids, xs, ys, ps, t):
        if xs.numel() == 0:
            return
        x = xs.cpu().numpy().astype(np.uint16)
        y = ys.cpu().numpy().astype(np.uint16)
        p = ps.cpu().numpy().astype(np.int8)
        ts = t.astype(np.float64) if isinstance(t, np.ndarray) else np.full(x.shape, float(t))
        self.pending.append((ts, x, y, p))
        self.n_total += x.size

    def flush_frame(self, t_now: float):
        """Hand the events of the frame(s) fed since the last call to the batcher."""
        if self.pending:
            ts, x, y, p = (np.concatenate(a) for a in zip(*self.pending))
            self.pending = []
            order = np.argsort(ts, kind="stable")
            ts, x, y, p = ts[order], x[order], y[order], p[order]
            if self.keep_all:
                self.chunks.append((ts, x, y, p))
        else:
            ts = np.zeros(0); x = y = np.zeros(0, np.uint16); p = np.zeros(0, np.int8)
        return self.batcher.push(ts, x, y, p, t_now)

    def save_h5(self, path: Path, width: int, height: int, meta: dict):
        import h5py

        path.parent.mkdir(parents=True, exist_ok=True)
        if self.chunks:
            ts, x, y, p = (np.concatenate(a) for a in zip(*self.chunks))
        else:
            ts = np.zeros(0); x = y = np.zeros(0, np.uint16); p = np.zeros(0, np.int8)
        with h5py.File(path, "w") as f:
            grp = f.create_group("front_camera")
            for name, arr in (("x", x), ("y", y), ("t", ts), ("p", p)):
                grp.create_dataset(name, data=arr, compression="gzip" if arr.size else None)
            grp.attrs["width"], grp.attrs["height"] = width, height
            for k, v in meta.items():
                grp.attrs[k] = v
        print(f"[EVIS] Saved {ts.size:,} events -> {path}", flush=True)


class EvisEventCamera:
    def __init__(self, args, camera_prim: str, sim_dt: float):
        import torch

        evis_root = Path(args.evis_path).expanduser().resolve()
        if not (evis_root / "dvs_gen").is_dir():
            raise RuntimeError(f"EVIS not found: {evis_root}/dvs_gen (set --evis-path)")
        sys.path.insert(0, str(evis_root))
        from dvs_gen.dvs import BatchedMultiCamProcessor, DVSNoiseCfg, DVSNoiseModel  # noqa: E402
        from dvs_gen.warp import bidir_warp_gap  # noqa: E402
        import omni.replicator.core as rep

        self.torch = torch
        self.rep = rep
        self.warp_fn = bidir_warp_gap
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.w, self.h = int(args.evis_width), int(args.evis_height)
        self.K = max(1, int(args.evis_warp))
        self.every = max(1, int(args.evis_every))
        self.key_dt = sim_dt * self.every
        self.source = args.evis_source
        self.batch_dt = float(args.evis_batch_ms) / 1000.0
        self.out = Path(args.evis_out).expanduser() if args.evis_out else None
        self.threshold = float(args.evis_threshold)

        if args.evis_aa.lower() != "keep":
            try:
                rep.settings.set_render_rtx_realtime(antialiasing=args.evis_aa)
                print(f"[EVIS] RTX antialiasing = {args.evis_aa}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[EVIS] could not set antialiasing={args.evis_aa!r}: {exc}", flush=True)

        self.product = rep.create.render_product(camera_prim, (self.w, self.h))
        names = ["HdrColor" if self.source == "hdr" else "rgb"]
        if self.K > 1:
            names += ["motion_vectors", "distance_to_image_plane"]
        self.annotators = {}
        for name in names:
            ann = rep.AnnotatorRegistry.get_annotator(name)
            ann.attach([self.product])
            self.annotators[name] = ann

        def make(threshold, keep_all, seed):
            rec = _BatchingRecorder(self.batch_dt, keep_all=keep_all)
            noise = None
            if args.evis_noise:
                cfg = DVSNoiseCfg(intensity_scale=255.0 if self.source == "ldr" else 1.0, seed=seed)
                noise = DVSNoiseModel(cfg, threshold)
            proc = BatchedMultiCamProcessor(
                rec, "front_camera", threshold=threshold, noise=noise,
                time_jitter=not args.evis_no_jitter, max_events=int(args.evis_max_events))
            proc._rng = np.random.default_rng(seed)      # reproducible event time jitter
            return rec, proc

        seed = int(args.evis_seed)
        self.recorder, self.proc = make(self.threshold, self.out is not None, seed)
        self.cal_thresholds = [float(x) for x in str(args.evis_cal_thresholds).split(",") if x.strip()]
        self.cal = [make(c, False, seed + 1 + i) for i, c in enumerate(self.cal_thresholds)]
        self.listeners = []       # callables(batch_record) (co-simulation plant)
        self._proc_since_batch = 0.0
        self._cal_time = 0.0

        self.prev = None          # (rgb, mv, depth, t) of the last keyframe (warp mode)
        self.started = False
        self.ready_deadline = time.monotonic() + 60.0
        self.frames_fed = 0
        self.proc_time = 0.0
        self.batches: list[tuple[float, int]] = []
        self.last_batch = None
        self._sum_n, self._n_b, self._t_pub = 0, 0, None
        self.epb_pub = self.img_pub = None
        self.log = None
        if args.evis_log:
            p = Path(args.evis_log).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            self.log = open(p, "w")
            cols = ["t_start", "n_events", "n_on", "n_off", "speed_mps", "proc_ms"]
            cols += [f"n_C{c:g}" for c in self.cal_thresholds]
            self.log.write(",".join(cols) + "\n")
        self.meta = dict(threshold=self.threshold, source=self.source, warp_K=self.K,
                         width=self.w, height=self.h, cal_thresholds=self.cal_thresholds,
                         jitter=not args.evis_no_jitter, max_events=int(args.evis_max_events),
                         seed=seed, evis_path=str(evis_root),
                         key_hz=1.0 / self.key_dt, noise=bool(args.evis_noise),
                         batch_ms=float(args.evis_batch_ms), aa=args.evis_aa)
        print(f"[EVIS] {self.w}x{self.h} source={self.source} C={self.threshold} "
              f"keyframes={1.0 / self.key_dt:.1f} Hz x K={self.K} -> {self.K / self.key_dt:.0f} Hz event model, "
              f"{args.evis_batch_ms:g} ms batches, device={self.device}", flush=True)

    # ── ROS ──────────────────────────────────────────────────
    def attach_ros(self, node, args):
        from std_msgs.msg import Float32
        from sensor_msgs.msg import Image

        self._Float32, self._Image = Float32, Image
        self.epb_pub = node.create_publisher(Float32, args.evis_epb_topic, 10)
        if args.evis_image_topic:
            self.img_pub = node.create_publisher(Image, args.evis_image_topic, 10)
        self._stamp = None
        print(f"[ROS2] EVIS EPB   -> {args.evis_epb_topic}", flush=True)
        if args.evis_image_topic:
            print(f"[ROS2] EVIS image -> {args.evis_image_topic}", flush=True)

    # ── frame grabbing ───────────────────────────────────────
    def _grab(self):
        """Current render as torch tensors, or None until the annotators deliver."""
        torch = self.torch
        src = np.asarray(self.annotators["HdrColor" if self.source == "hdr" else "rgb"].get_data())
        if src.ndim != 3 or src.shape[:2] != (self.h, self.w):
            return None
        rgb = torch.from_numpy(np.ascontiguousarray(src[..., :3], dtype=np.float32)).to(self.device)[None]
        mv = depth = None
        if self.K > 1:
            m = np.asarray(self.annotators["motion_vectors"].get_data())
            d = np.asarray(self.annotators["distance_to_image_plane"].get_data())
            if m.ndim != 3 or d.ndim < 2:
                return None
            mv = torch.nan_to_num(torch.from_numpy(np.ascontiguousarray(m[..., :2], dtype=np.float32)))
            depth = torch.nan_to_num(torch.from_numpy(np.ascontiguousarray(
                d[..., 0] if d.ndim == 3 else d, dtype=np.float32)), posinf=1e4, neginf=1e4)
            mv, depth = mv.to(self.device)[None], depth.to(self.device)[None]
        return rgb, mv, depth

    # ── per simulation frame ─────────────────────────────────
    def step(self, frame: int, t: float, speed: float = float("nan")):
        """Call once per simulation frame after simulation_app.update(); t = sim time [s]."""
        if frame % self.every:
            return
        snap = self._grab()
        if snap is None:
            if not self.started and time.monotonic() > self.ready_deadline:
                raise RuntimeError("EVIS render product delivered no frames within 60 s")
            return
        self.started = True
        t0 = time.perf_counter()
        rgb, mv, depth = snap
        t_fed = None
        if self.K == 1:
            self.proc(rgb, t)
            self.frames_fed += 1
            t_fed = t
            if self.cal:
                if self.device == "cuda":
                    self.torch.cuda.synchronize()
                t1 = time.perf_counter()
                for _rec, proc in self.cal:
                    proc(rgb, t)
                if self.device == "cuda":
                    self.torch.cuda.synchronize()
                self._cal_time += time.perf_counter() - t1
                t0 += time.perf_counter() - t1      # keep proc_time = primary model only
        else:
            # Feed the previous keyframe and the K-1 frames warped towards the current
            # one (EVIS DVSCamera.warp_and_process); the current keyframe is fed next time.
            if self.prev is not None:
                A, mvA, dA, tA = self.prev
                self.proc(A, tA)
                dt_fine = (t - tA) / self.K
                mids = self.warp_fn(A, rgb, mvA, mv, self.K, depthA=dA, depthB=depth)
                for i, f in enumerate(mids):
                    self.proc(f, tA + (i + 1) * dt_fine)
                self.frames_fed += self.K
                t_fed = tA + (self.K - 1) * dt_fine
            self.prev = (rgb, mv, depth, t)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        dt_proc = time.perf_counter() - t0
        self.proc_time += dt_proc
        self._proc_since_batch += dt_proc

        if t_fed is not None:
            cal_out = [rec.flush_frame(t_fed) for rec, _p in self.cal]
            for k, (t_start, ev) in enumerate(self.recorder.flush_frame(t_fed)):
                cal_n = []
                for out in cal_out:
                    t_c, ev_c = out[k]
                    assert abs(t_c - t_start) < 1e-9, "calibration batch boundaries diverged"
                    cal_n.append(int(ev_c.size))
                self._on_batch(t_start, ev, speed, cal_n)

    def realign(self, t0: float):
        """Start a new batch grid at simulation time t0 (episode start): drop every event not
        yet batched. The pixel reference levels are kept (a real sensor is not reset). Call it
        right after step() of the frame at time t0."""
        sys.path.insert(0, str(HERE.parent / "pc"))
        from daro_hil.events import Batcher  # noqa: E402

        for rec in [self.recorder] + [r for r, _p in self.cal]:
            rec.pending = []
            rec.batcher = Batcher(self.batch_dt, EVENT_DTYPE)
            rec.batcher.t_start = float(t0)
        self._proc_since_batch = 0.0
        self._sum_n, self._n_b, self._t_pub = 0, 0, None

    def _on_batch(self, t_start: float, ev: np.ndarray, speed: float, cal_n=()):
        n = int(ev.size)
        n_on = int(np.count_nonzero(ev["p"] > 0))
        rec = dict(t_start=float(t_start), t_end=float(t_start) + self.batch_dt, n_events=n,
                   n_on=n_on, n_off=n - n_on, proc_ms=1e3 * self._proc_since_batch,
                   threshold=self.threshold, **{f"n_C{c:g}": v for c, v in zip(self.cal_thresholds, cal_n)})
        self._proc_since_batch = 0.0
        self.batches.append((t_start, n))
        self.last_batch = ev
        for fn in self.listeners:
            fn(rec)
        if self.log is not None:
            row = [f"{t_start:.4f}", str(n), str(n_on), str(n - n_on), f"{speed:.3f}",
                   f"{rec['proc_ms']:.3f}"] + [str(v) for v in cal_n]
            self.log.write(",".join(row) + "\n")
        self._sum_n += n
        self._n_b += 1
        if self._t_pub is None:
            self._t_pub = t_start
        if self.epb_pub is not None and t_start - self._t_pub >= 1.0 - 1e-9:
            self.epb_pub.publish(self._Float32(data=float(self._sum_n / self._n_b)))
            self._sum_n, self._n_b, self._t_pub = 0, 0, t_start
        if self.img_pub is not None:
            self.img_pub.publish(self._event_image(ev, t_start))

    def _event_image(self, ev, t_start):
        img = np.zeros((self.h, self.w, 3), np.uint8)
        on = ev["p"] > 0
        img[ev["y"][on], ev["x"][on]] = (255, 60, 60)
        img[ev["y"][~on], ev["x"][~on]] = (40, 160, 255)
        msg = self._Image()
        sec = int(t_start)
        msg.header.stamp.sec, msg.header.stamp.nanosec = sec, int((t_start - sec) * 1e9)
        msg.header.frame_id = "camera_right"
        msg.height, msg.width, msg.encoding, msg.step = self.h, self.w, "rgb8", 3 * self.w
        msg.data = img.tobytes()
        return msg

    def save_event_image(self, path: Path):
        if self.last_batch is None:
            return
        import imageio.v3 as iio  # bundled with Isaac Sim
        ev = self.last_batch
        img = np.zeros((self.h, self.w, 3), np.uint8)
        on = ev["p"] > 0
        img[ev["y"][on], ev["x"][on]] = (255, 60, 60)
        img[ev["y"][~on], ev["x"][~on]] = (40, 160, 255)
        iio.imwrite(path, img)

    def summary(self) -> str:
        n = np.array([b[1] for b in self.batches[1:]], float)  # skip the reference batch
        if n.size == 0:
            return "[EVIS] no complete batches"
        return (f"[EVIS] batches={n.size} events/batch mean={n.mean():,.0f} median={np.median(n):,.0f} "
                f"p95={np.percentile(n, 95):,.0f} total={self.recorder.n_total:,} "
                f"event-model frames={self.frames_fed} cal_thresholds={len(self.cal)} "
                f"processing={1e3 * self.proc_time / max(self.frames_fed, 1):.2f} ms/frame")

    def close(self):
        print(self.summary(), flush=True)
        if self.log is not None:
            self.log.close()
        if self.out is not None:
            self.recorder.save_h5(self.out, self.w, self.h, self.meta)
        for ann in self.annotators.values():
            try:
                ann.detach()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.product.destroy()
        except Exception:  # noqa: BLE001
            pass
