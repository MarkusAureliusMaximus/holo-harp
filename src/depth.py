"""Depth from one or two cameras, and the "air press" (poke) gesture.

One camera: MediaPipe also gives each hand in metres ("world landmarks").
Comparing the size of the palm in metres with its size in pixels gives the
distance to the camera (pinhole model). Only the sideways part of each palm
bone is used, so tilting the hand does not fool it.

Two calibrated cameras: true triangulated millimetres (src/stereo.py).
"""

from collections import deque

import numpy as np

from src.stereo import PALM_BONES

PALM_POINTS = (0, 5, 9, 13, 17)


def mono_xyz(px, world, K):
    """px: (21,2) pixels, world: (21,3) metres, K: 3x3. Returns (21,3) mm in the camera frame, or None."""
    px = np.asarray(px, np.float64)
    world = np.asarray(world, np.float64)
    f = (K[0, 0] + K[1, 1]) / 2.0
    cx, cy = K[0, 2], K[1, 2]
    px_len = sum(np.linalg.norm(px[a] - px[b]) for a, b in PALM_BONES)
    w_len = sum(np.linalg.norm(world[a, :2] - world[b, :2]) for a, b in PALM_BONES)
    if px_len < 1e-6 or w_len < 1e-6:
        return None
    z = f * (w_len * 1000.0) / px_len
    anchor_px = px[list(PALM_POINTS)].mean(axis=0)
    anchor_w = world[list(PALM_POINTS)].mean(axis=0)
    anchor = np.array([(anchor_px[0] - cx) * z / f, (anchor_px[1] - cy) * z / f, z])
    return anchor + (world - anchor_w) * 1000.0


class PokeDetector:
    """A quick push of the index fingertip toward the camera = a press.

    Fires once per push. The finger must come back a little (or wait) before
    the next press, so holding still near the camera does not repeat.
    """

    def __init__(self, push_mm=45.0, window_s=0.25, cooldown_s=0.35, rearm_mm=20.0, max_sideways=1.3):
        self.push_mm = float(push_mm)
        self.window_s = float(window_s)
        self.cooldown_s = float(cooldown_s)
        self.rearm_mm = float(rearm_mm)
        self.max_sideways = float(max_sideways)
        self.history = deque()
        self.ready_at = 0.0
        self.armed = True
        self.lowest = None

    def update(self, tip_xyz, now):
        tip = np.asarray(tip_xyz, np.float64)
        self.history.append((now, tip))
        while self.history and now - self.history[0][0] > self.window_s:
            self.history.popleft()
        if not self.armed:
            self.lowest = tip[2] if self.lowest is None else min(self.lowest, tip[2])
            if tip[2] - self.lowest >= self.rearm_mm or now - self.ready_at > 0.6:
                self.armed = True
                self.lowest = None
        if not self.armed or now < self.ready_at or len(self.history) < 3:
            return False
        farthest = max(self.history, key=lambda item: item[1][2])
        dz = farthest[1][2] - tip[2]
        sideways = float(np.linalg.norm(farthest[1][:2] - tip[:2]))
        if dz >= self.push_mm and sideways <= self.max_sideways * dz:
            self.ready_at = now + self.cooldown_s
            self.armed = False
            self.lowest = tip[2]
            self.history.clear()
            return True
        return False


class DepthRange:
    """Learns how near and far the player usually reaches, so depth games fit the room."""

    def __init__(self, near_mm=350.0, far_mm=750.0, min_span=160.0, auto=True):
        self.default = (float(near_mm), float(far_mm))
        self.min_span = float(min_span)
        self.auto = auto
        self.samples = deque(maxlen=600)

    def add(self, z_mm):
        if z_mm is not None and 100.0 < z_mm < 3000.0:
            self.samples.append(float(z_mm))

    def range(self):
        near, far = self.default
        if self.auto and len(self.samples) >= 60:
            arr = np.array(self.samples)
            near, far = float(np.percentile(arr, 8)), float(np.percentile(arr, 92))
        if far - near < self.min_span:
            mid = (far + near) / 2.0
            near, far = mid - self.min_span / 2.0, mid + self.min_span / 2.0
        return near, far

    def layer(self, z_mm, layers):
        """0 = nearest layer ... layers-1 = farthest. Also returns position 0..1."""
        near, far = self.range()
        pos = (z_mm - near) / (far - near)
        pos = min(1.0, max(0.0, pos))
        return min(layers - 1, int(pos * layers)), pos
