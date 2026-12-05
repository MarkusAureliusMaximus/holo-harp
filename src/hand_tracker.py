"""
Local webcam hand tracker, one or two cameras.

Frames are read from the camera, scored on this machine, and discarded.
This module does not open a network connection and does not save video.

Robustness for cheap or dim webcams:
- A capture thread per camera keeps only the newest frames (with timestamps).
- MJPG is requested AFTER the resolution. With DirectShow the other order
  silently falls back to YUY2, which runs a 720p webcam at about 10 fps.
- Dim pictures are brightened and flat ones get local contrast before tracking.
- MediaPipe runs on a 640-px copy. Landmarks are scaled back.
- Each hand keeps a stable id by position, not by its Left/Right guess.
- Landmarks are smoothed (One Euro filter) and held through short dropouts.

Pinch (v3) is checked in 3D so twisting the hand does not fake it:
- thumb-to-index distance is measured in metres (MediaPipe world landmarks)
  or millimetres (stereo), divided by palm length;
- the flat on-screen distance has to agree;
- separate on/off thresholds, and it must hold for a couple of frames;
- a new pinch cannot start while the palm is edge-on to the camera.

Two cameras: both are read at once, frames are paired by timestamp, the hand
model runs on both in parallel, and matching hands are triangulated into
millimetres (src/stereo.py). With one camera, or before calibration, depth is
estimated from the hand's size (src/depth.py).
"""

import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from src.depth import PokeDetector, mono_xyz
from src.filters import OneEuroFilter
from src.hand_utils import INDEX_TIP, MIDDLE_MCP, THUMB_TIP, WRIST, dist, hand_scale
from src.stereo import StereoCalibration, intrinsics_from_fov

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(PROJECT_ROOT, "models", "hand_landmarker.task")

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)


class LightingAdjuster:
    """Brightens dark frames and boosts flat ones. Cheap enough to run every frame."""

    def __init__(self, config=None):
        cfg = (config or {}).get("lighting", {})
        self.enabled = bool(cfg.get("auto", True))
        self.target = float(cfg.get("target_brightness", 115))
        self.low = float(cfg.get("low_light", 95))
        self.too_dark = float(cfg.get("too_dark", 35))
        self.boost_display = bool(cfg.get("boost_display", True))
        self.clahe_enabled = bool(cfg.get("clahe", True))
        self.flat_contrast = float(cfg.get("flat_contrast", 38))
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._lut_gamma = None
        self._lut = None
        self.brightness = 128.0
        self.contrast = 50.0
        self.gamma = 1.0

    def _lut_for(self, gamma):
        gamma = round(gamma, 2)
        if gamma != self._lut_gamma:
            table = ((np.arange(256) / 255.0) ** gamma) * 255.0
            self._lut = np.clip(table, 0, 255).astype(np.uint8)
            self._lut_gamma = gamma
        return self._lut

    def measure(self, frame):
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.brightness = 0.85 * self.brightness + 0.15 * float(gray.mean())
        self.contrast = 0.85 * self.contrast + 0.15 * float(gray.std())
        return self.brightness, self.contrast

    def apply(self, frame):
        """Return (display_frame, inference_frame, info)."""
        brightness, contrast = self.measure(frame)
        info = {"brightness": brightness, "contrast": contrast, "boosted": False,
                "too_dark": brightness < self.too_dark}
        if not self.enabled:
            self.gamma = 1.0
            return frame, frame, info
        infer = frame
        if brightness < self.low:
            mean_n = max(0.02, brightness / 255.0)
            gamma = float(np.clip(np.log(self.target / 255.0) / np.log(mean_n), 0.35, 1.0))
            self.gamma = gamma
            infer = cv2.LUT(frame, self._lut_for(gamma))
            info["boosted"] = True
        else:
            self.gamma = 1.0
        if self.clahe_enabled and (contrast < self.flat_contrast or info["boosted"]):
            lab = cv2.cvtColor(infer, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
            infer = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            info["boosted"] = True
        display = infer if (self.boost_display and info["boosted"]) else frame
        info["gamma"] = self.gamma
        return display, infer, info


class _Track:
    def __init__(self, track_id, min_cutoff, beta, poke_cfg):
        self.id = track_id
        self.filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self.world_filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta * 50)
        self.xyz_filter = OneEuroFilter(min_cutoff=1.0, beta=0.01)
        self.poke = PokeDetector(**poke_cfg)
        self.points = None
        self.world = None
        self.xyz = None
        self.depth_source = None
        self.last_seen = 0.0
        self.right_votes = 0.0
        self.pinch = False
        self.pinch_on_frames = 0
        self.pinch_off_frames = 0
        self.pinch_since = None


def _detection_parts(det):
    if isinstance(det, dict):
        return det.get("label", "Hand"), det["pts"], det.get("world"), det.get("xyz")
    label, pts = det[0], det[1]
    return label, pts, (det[2] if len(det) > 2 else None), None


class HandPipeline:
    """Turns raw landmark lists into stable, smoothed hands. No camera needed, so it is testable."""

    def __init__(self, config=None):
        config = config or {}
        track_cfg = config.get("tracking", {})
        gest_cfg = config.get("gestures", {})
        depth_cfg = config.get("depth", {})
        self.fov = float(config.get("stereo", {}).get("fov_deg", 78.0))
        self.smoothing = bool(track_cfg.get("smoothing", True))
        self.min_cutoff = float(track_cfg.get("smooth_min_cutoff", 1.4))
        self.beta = float(track_cfg.get("smooth_beta", 0.015))
        self.grace_s = float(track_cfg.get("dropout_grace", 0.15))
        self.match_frac = float(track_cfg.get("match_distance", 0.22))
        # 3D pinch: thumb-index distance / palm length.
        self.pinch_on = float(gest_cfg.get("pinch_on_ratio", 0.30))
        self.pinch_off = float(gest_cfg.get("pinch_off_ratio", 0.45))
        # On-screen distance must also be small (stops a twisted hand faking it, or the 3D model guessing wrong).
        self.pinch_2d_max = float(gest_cfg.get("pinch_2d_max_ratio", 0.45))
        self.pinch_hold_frames = int(gest_cfg.get("pinch_hold_frames", 2))
        self.pinch_release_frames = int(gest_cfg.get("pinch_release_frames", 2))
        self.edge_on_limit = float(gest_cfg.get("edge_on_visibility", 0.22))
        self.poke_enabled = bool(depth_cfg.get("poke_enabled", True))
        self.poke_mm_stereo = float(depth_cfg.get("poke_mm_stereo", 40))
        self.poke_mm_mono = float(depth_cfg.get("poke_mm_mono", 60))
        self.poke_cfg = {
            "push_mm": self.poke_mm_mono,
            "window_s": float(depth_cfg.get("poke_window", 0.25)),
            "cooldown_s": float(depth_cfg.get("poke_cooldown", 0.35)),
        }
        self.mono_scale = 1.0
        self.tracks = []
        self._next_id = 1

    def reset(self):
        self.tracks = []

    def update(self, detections, width, height, now, K=None):
        """detections: list of dicts {label, pts (normalised 21x3), world (21x3 m)?, xyz (21x3 mm)?}
        or (label, pts) tuples. Returns hand dicts."""
        if K is None:
            K = intrinsics_from_fov(width, height, self.fov)
        max_jump = self.match_frac * max(width, height)
        raw = []
        for det in detections:
            label, pts, world, xyz = _detection_parts(det)
            arr = np.array([[p[0] * width, p[1] * height, p[2]] for p in pts], dtype=np.float64)
            world = None if world is None else np.asarray(world, np.float64)
            source = None
            if xyz is not None:
                xyz = np.asarray(xyz, np.float64)
                source = "stereo"
                if world is not None:
                    mono = mono_xyz(arr[:, :2], world, K)
                    if mono is not None and mono[9, 2] > 0:
                        self.mono_scale = 0.95 * self.mono_scale + 0.05 * float(xyz[9, 2] / mono[9, 2])
            elif world is not None:
                mono = mono_xyz(arr[:, :2], world, K)
                if mono is not None:
                    xyz = mono * self.mono_scale
                    source = "mono"
            raw.append((label, arr, world, xyz, source))

        def centre(arr):
            return (arr[WRIST, :2] + arr[MIDDLE_MCP, :2]) / 2.0

        pairs = []
        for di, item in enumerate(raw):
            for ti, track in enumerate(self.tracks):
                if track.points is None:
                    continue
                d = float(np.linalg.norm(centre(item[1]) - centre(track.points)))
                if d <= max_jump:
                    pairs.append((d, di, ti))
        pairs.sort()
        used_d, used_t, match = set(), set(), {}
        for _d, di, ti in pairs:
            if di in used_d or ti in used_t:
                continue
            used_d.add(di)
            used_t.add(ti)
            match[di] = self.tracks[ti]

        hands = []
        live = set()
        for di, (label, arr, world, xyz, source) in enumerate(raw):
            track = match.get(di)
            if track is None:
                track = _Track(f"hand-{self._next_id}", self.min_cutoff, self.beta, self.poke_cfg)
                self._next_id += 1
                self.tracks.append(track)
            vote = 1.0 if label == "Right" else -1.0 if label == "Left" else 0.0
            track.right_votes = 0.8 * track.right_votes + 0.2 * vote if track.points is not None else vote
            if self.smoothing:
                arr = track.filter(arr, now)
                if world is not None:
                    world = track.world_filter(world, now)
                if xyz is not None:
                    if track.depth_source not in (None, source):
                        track.xyz_filter.reset()
                    xyz = track.xyz_filter(xyz, now)
            track.points = arr
            track.world = world
            track.xyz = xyz
            track.depth_source = source
            track.last_seen = now
            live.add(track.id)
            hands.append(self._emit(track, predicted=False, now=now))

        keep = []
        for track in self.tracks:
            if track.id in live:
                keep.append(track)
            elif now - track.last_seen <= self.grace_s and track.points is not None:
                keep.append(track)
                hands.append(self._emit(track, predicted=True, now=now))
        self.tracks = keep
        return hands

    def _pinch_measure(self, track, landmarks, scale):
        ratio_2d = dist(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / scale
        pts3 = None
        if track.xyz is not None and track.depth_source == "stereo":
            pts3 = track.xyz
        elif track.world is not None:
            pts3 = track.world
        if pts3 is None:
            return ratio_2d, ratio_2d, 1.0
        palm = float(np.linalg.norm(pts3[WRIST] - pts3[MIDDLE_MCP]))
        ratio_3d = float(np.linalg.norm(pts3[THUMB_TIP] - pts3[INDEX_TIP])) / max(palm, 1e-9)
        # How face-on the palm is: on-screen palm width vs its true width (1 = facing camera, 0 = edge-on).
        width_px = dist(landmarks[5], landmarks[17]) / scale
        width_3d = float(np.linalg.norm(pts3[5] - pts3[17])) / max(palm, 1e-9)
        visibility = min(1.0, width_px / max(width_3d, 1e-6))
        return ratio_3d, ratio_2d, visibility

    def _emit(self, track, predicted, now):
        pts = track.points
        landmarks = [(int(round(p[0])), int(round(p[1])), float(p[2])) for p in pts]
        scale = hand_scale(landmarks)
        ratio, ratio_2d, visibility = self._pinch_measure(track, landmarks, scale)
        edge_on = visibility < self.edge_on_limit
        if not predicted:
            closed = ratio < self.pinch_on and ratio_2d < self.pinch_2d_max and not edge_on
            opened = ratio > self.pinch_off
            if track.pinch:
                track.pinch_off_frames = track.pinch_off_frames + 1 if opened else 0
                if track.pinch_off_frames >= self.pinch_release_frames:
                    track.pinch = False
                    track.pinch_on_frames = 0
            else:
                track.pinch_on_frames = track.pinch_on_frames + 1 if closed else 0
                if track.pinch_on_frames >= self.pinch_hold_frames:
                    track.pinch = True
                    track.pinch_off_frames = 0
        poke = False
        depth = None
        xyz_list = None
        if track.xyz is not None:
            depth = float(track.xyz[INDEX_TIP, 2])
            xyz_list = [tuple(float(v) for v in p) for p in track.xyz]
            if self.poke_enabled and not predicted:
                track.poke.push_mm = self.poke_mm_stereo if track.depth_source == "stereo" else self.poke_mm_mono
                poke = track.poke.update(track.xyz[INDEX_TIP], now)
        label = "Right" if track.right_votes >= 0 else "Left"
        return {
            "id": track.id,
            "label": label,
            "landmarks": landmarks,
            "scale": scale,
            "pinch": track.pinch,
            "pinch_ratio": ratio,
            "pinch_ratio_2d": ratio_2d,
            "edge_on": edge_on,
            "predicted": predicted,
            "xyz": xyz_list,
            "depth": depth,
            "depth_source": track.depth_source,
            "poke": poke and not track.pinch,
        }


class _CaptureThread:
    """Keeps the newest few frames, each stamped with the time it arrived."""

    def __init__(self, cap, name="camera"):
        self.cap = cap
        self._lock = threading.Lock()
        self._frames = deque(maxlen=4)
        self._new = threading.Event()
        self._running = True
        self.failures = 0
        self.count = 0
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self):
        while self._running:
            ok, frame = self.cap.read()
            stamp = time.monotonic()
            if not ok or frame is None:
                self.failures += 1
                time.sleep(0.01)
                continue
            self.failures = 0
            self.count += 1
            with self._lock:
                self._frames.append((stamp, frame))
            self._new.set()

    def latest(self, timeout=0.5):
        if not self._new.wait(timeout):
            return None, None
        with self._lock:
            self._new.clear()
            return self._frames[-1] if self._frames else (None, None)

    def closest(self, stamp):
        with self._lock:
            if not self._frames:
                return None, None
            return min(self._frames, key=lambda item: abs(item[0] - stamp))

    def stop(self):
        self._running = False
        self._thread.join(timeout=1.0)


def open_camera(index, width, height, fps=30, mjpg=True):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(int(index), backend)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if mjpg:
        # Must come after the size with DirectShow, or the camera stays in slow YUY2.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class _Detector:
    def __init__(self, mp, model_path, track_cfg):
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=int(track_cfg.get("max_hands", 2)),
            min_hand_detection_confidence=float(track_cfg.get("min_detection_confidence", 0.5)),
            min_hand_presence_confidence=float(track_cfg.get("min_presence_confidence", 0.5)),
            min_tracking_confidence=float(track_cfg.get("min_tracking_confidence", 0.5)),
        )
        self.mp = mp
        self.landmarker = HandLandmarker.create_from_options(options)
        self.last_ts = 0

    def detect(self, image_bgr, infer_width):
        h, w = image_bgr.shape[:2]
        if infer_width and w > infer_width:
            s = infer_width / float(w)
            image_bgr = cv2.resize(image_bgr, (infer_width, int(h * s)), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = int(time.monotonic() * 1000)
        if ts <= self.last_ts:
            ts = self.last_ts + 1
        self.last_ts = ts
        result = self.landmarker.detect_for_video(mp_image, ts)
        dets = []
        worlds = result.hand_world_landmarks or []
        for i, hand in enumerate(result.hand_landmarks or []):
            label = "Hand"
            if i < len(result.handedness or []) and result.handedness[i]:
                label = result.handedness[i][0].category_name or "Hand"
            world = None
            if i < len(worlds):
                world = [(lm.x, lm.y, lm.z) for lm in worlds[i]]
            dets.append({"label": label, "pts": [(lm.x, lm.y, lm.z) for lm in hand], "world": world})
        return dets

    def close(self):
        self.landmarker.close()


class HandTracker:
    def __init__(self, camera_id=0, config=None, model_path=None):
        import mediapipe as mp

        config = config or {}
        cam_cfg = config.get("camera", {})
        track_cfg = config.get("tracking", {})
        st_cfg = config.get("stereo", {})
        self.config = config
        self.mirror = cam_cfg.get("mirror", True)
        self.infer_width = int(track_cfg.get("inference_width", 640))
        self.model_path = model_path or DEFAULT_MODEL
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(
                "Hand model not found at "
                f"{self.model_path}. The app does not download models while it runs. "
                "See models/SOURCE.txt for the official local file."
            )
        mjpg = cam_cfg.get("mjpg", True)
        size = (cam_cfg.get("width", 1280), cam_cfg.get("height", 720), cam_cfg.get("fps", 30))
        second = st_cfg.get("secondary_index") if st_cfg.get("enabled", True) else None
        self.camera_index = int(camera_id)
        self.cap = open_camera(camera_id, *size, mjpg)
        if self.cap is None:
            # The configured camera is unplugged: fall back to any other camera.
            candidates = ([int(second)] if second is not None else []) + list(range(4))
            for other in candidates:
                if other == int(camera_id):
                    continue
                self.cap = open_camera(other, *size, mjpg)
                if self.cap is not None:
                    print(f"Camera {camera_id} not found. Using camera {other}.")
                    self.camera_index = other
                    second = None
                    break
        if self.cap is None:
            raise RuntimeError(
                f"Could not open camera {camera_id}. Close other camera apps, or run with --camera 0."
            )
        self.camera_size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.fov = float(st_cfg.get("fov_deg", 78.0))

        # Second camera (optional).
        self.cap2 = None
        self.camera2_size = None
        self.camera2_index = None
        self.stereo_error = ""
        if second is not None and int(second) != self.camera_index:
            self.camera2_index = int(second)
            self.cap2 = open_camera(second, *size, mjpg)
            if self.cap2 is None:
                self.stereo_error = f"second camera {second} not found"
            else:
                self.camera2_size = (int(self.cap2.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                     int(self.cap2.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.calib_path = os.path.join(PROJECT_ROOT, st_cfg.get("calibration_file", "config/stereo_calibration.yaml"))
        self.calibration = StereoCalibration.load(self.calib_path) if self.cap2 is not None else None
        if self.calibration is not None and (tuple(self.calibration.size1) != self.camera_size
                                             or tuple(self.calibration.size2) != tuple(self.camera2_size)):
            self.stereo_error = "calibration was made at another resolution - recalibrate"
            self.calibration = None
        self.max_skew_s = float(st_cfg.get("max_skew_ms", 40)) / 1000.0
        self.max_reproj = float(st_cfg.get("max_reprojection_px", 40))
        self.process_secondary = False  # forced on by the calibration screen

        self.detectors = [_Detector(mp, self.model_path, track_cfg)]
        if self.cap2 is not None:
            self.detectors.append(_Detector(mp, self.model_path, track_cfg))
            self._pool = ThreadPoolExecutor(max_workers=2)
        else:
            self._pool = None
        self.lighting = LightingAdjuster(config)
        self.lighting2 = LightingAdjuster(config)
        self.pipeline = HandPipeline(config)
        self.K1 = intrinsics_from_fov(self.camera_size[0], self.camera_size[1], self.fov)
        self.light_info = {}
        self.stats = {"skew_ms": None, "reproj_px": None, "stereo_hands": 0}
        self.raw = {}
        self.secondary_frame = None
        self._bad_reproj_since = None
        self._capture = _CaptureThread(self.cap, "camera1")
        self._capture2 = _CaptureThread(self.cap2, "camera2") if self.cap2 is not None else None

    # --- state -------------------------------------------------------------------
    @property
    def camera_failing(self):
        return self._capture.failures > 60

    @property
    def has_second_camera(self):
        return self.cap2 is not None

    @property
    def stereo_state(self):
        if self.cap2 is None:
            return "single"
        return "on" if self.calibration is not None else "uncalibrated"

    def set_calibration(self, calib):
        self.calibration = calib
        if calib is not None:
            self.K1 = calib.K1
            self.stereo_error = ""
            calib.save(self.calib_path)

    # --- frames ------------------------------------------------------------------
    def get_frame(self):
        stamp, frame = self._capture.latest(timeout=0.5)
        if frame is None:
            return None, []
        if self.mirror:
            frame = cv2.flip(frame, 1)
        display, infer, self.light_info = self.lighting.apply(frame)
        height, width = frame.shape[:2]

        use_second = self._capture2 is not None and (self.calibration is not None or self.process_secondary)
        frame2 = infer2 = None
        if use_second:
            stamp2, frame2 = self._capture2.closest(stamp)
            if frame2 is not None:
                self.stats["skew_ms"] = round((stamp2 - stamp) * 1000.0, 1)
                if abs(stamp2 - stamp) > self.max_skew_s * 3:
                    frame2 = None  # second camera stalled
            if frame2 is not None:
                if self.mirror:
                    frame2 = cv2.flip(frame2, 1)
                disp2, infer2, _info2 = self.lighting2.apply(frame2)
                self.secondary_frame = disp2

        if infer2 is not None and self._pool is not None:
            f1 = self._pool.submit(self.detectors[0].detect, infer, self.infer_width)
            f2 = self._pool.submit(self.detectors[1].detect, infer2, self.infer_width)
            dets1, dets2 = f1.result(), f2.result()
        else:
            dets1, dets2 = self.detectors[0].detect(infer, self.infer_width), []

        self.raw = {"frames": (frame, frame2), "dets": (dets1, dets2),
                    "sizes": (self.camera_size, self.camera2_size), "stamp": stamp}

        if self.calibration is not None and dets1 and dets2:
            w2, h2 = self.camera2_size
            px1 = [np.array([(p[0] * width, p[1] * height) for p in d["pts"]]) for d in dets1]
            px2 = [np.array([(p[0] * w2, p[1] * h2) for p in d["pts"]]) for d in dets2]
            matches = self.calibration.match_hands(px1, px2, self.max_reproj)
            errs = []
            for i, (xyz, err) in matches.items():
                dets1[i]["xyz"] = xyz
                errs.append(err)
            self.stats["stereo_hands"] = len(matches)
            self.stats["reproj_px"] = round(float(np.mean(errs)), 1) if errs else None
            self._watch_calibration(bool(matches), stamp)
        else:
            self.stats["stereo_hands"] = 0

        hands = self.pipeline.update(dets1, width, height, time.monotonic(), K=self.K1)
        return display, hands

    def _watch_calibration(self, matched, now):
        """If both cameras see hands but they never line up, the cameras moved or swapped."""
        if matched:
            self._bad_reproj_since = None
            if self.stereo_error.startswith("stereo views"):
                self.stereo_error = ""
        else:
            self._bad_reproj_since = self._bad_reproj_since or now
            if now - self._bad_reproj_since > 4.0:
                self.stereo_error = "stereo views do not line up - cameras moved? press s to recalibrate"

    def release(self):
        self._capture.stop()
        if self._capture2 is not None:
            self._capture2.stop()
        self.cap.release()
        if self.cap2 is not None:
            self.cap2.release()
        for det in self.detectors:
            det.close()
        if self._pool is not None:
            self._pool.shutdown(wait=False)


def draw_hand(frame, landmarks, color=(180, 255, 210), dim=False):
    if len(landmarks) < 21:
        return
    if dim:
        color = tuple(int(c * 0.45) for c in color)
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, landmarks[start][:2], landmarks[end][:2], color, 2, cv2.LINE_AA)
    for index, point in enumerate(landmarks):
        radius = 6 if index in (4, 8) else 3
        tip_color = (0, 255, 255) if index in (4, 8) else (220, 255, 240)
        cv2.circle(frame, point[:2], radius, tip_color, -1, cv2.LINE_AA)
