"""Hologram Lab. Your hands as a 3D hologram you can spin around, with
floating orbs to touch in real 3D space.

Touch an orb with any fingertip and it rings: high orbs ring high notes.
v = change the 3D camera (orbit, front, side, top), a = red/cyan 3D glasses mode.
"""

import math
import random

import numpy as np

from src.view3d import OrbitCamera

SCALE = [261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33, 659.25, 783.99, 880.00]
COLORS = [(255, 120, 80), (60, 220, 255), (120, 255, 120), (255, 90, 220), (80, 160, 255), (255, 255, 120)]


class HoloLab:
    def __init__(self, config=None, seed=None):
        cfg = (config or {}).get("lab", {})
        self.count = int(cfg.get("orbs", 6))
        self.rng = random.Random(seed)
        self.kids = False
        self.camera = OrbitCamera()
        self.anaglyph = bool(cfg.get("anaglyph", False))
        self.centre = np.array([0.0, 0.0, 550.0])
        self.span = np.array([230.0, 150.0, 160.0])
        self.orbs = []
        self.touched = 0
        self.pending = []  # (respawn_time)
        self.message = "Touch the floating orbs!"
        self.message_until = None
        self.depth_source = None

    def set_audience(self, kids, now=0.0):
        self.kids = bool(kids)

    def reset(self, now):
        self.orbs = [self._new_orb() for _ in range(self.count)]
        self.pending = []
        self.message_until = now + 3.0

    def _new_orb(self):
        r = 55.0 if self.kids else 38.0
        off = np.array([self.rng.uniform(-1, 1), self.rng.uniform(-1, 1), self.rng.uniform(-1, 1)]) * self.span
        pos = self.centre + off
        return {"pos": pos.tolist(), "r": r, "color": self.rng.choice(COLORS), "flash": 0.0}

    def update(self, hands, now, dt=1 / 30.0):
        if self.message_until is None:
            self.reset(now)
        if self.message and now > self.message_until:
            self.message = ""
        live = [h for h in hands if h.get("xyz") and not h.get("predicted")]
        if live:
            palm = np.mean([np.asarray(h["xyz"])[9] for h in live], axis=0)
            # Orbs drift to where the player actually plays.
            self.centre = 0.97 * self.centre + 0.03 * palm
            self.depth_source = live[0].get("depth_source")
        self.camera.update(now, self.centre)
        events = []
        tips = []
        for h in live:
            pts = np.asarray(h["xyz"])
            tips.extend(pts[[4, 8, 12, 16, 20]])
        for orb in self.orbs:
            orb["flash"] = max(0.0, orb["flash"] - dt * 3)
        keep = []
        for orb in self.orbs:
            pos = np.asarray(orb["pos"])
            if any(np.linalg.norm(t - pos) <= orb["r"] + 12.0 for t in tips):
                self.touched += 1
                height = (self.centre[1] + self.span[1] - pos[1]) / (2 * self.span[1])
                idx = int(min(len(SCALE) - 1, max(0, height * len(SCALE))))
                events.append({"type": "orb", "freq": SCALE[idx], "color": orb["color"], "pos3d": orb["pos"]})
                self.pending.append(now + 0.7)
            else:
                keep.append(orb)
        self.orbs = keep
        due = [t for t in self.pending if t <= now]
        self.pending = [t for t in self.pending if t > now]
        for _ in due:
            orb = self._new_orb()
            orb["flash"] = 1.0
            self.orbs.append(orb)
        return events

    def view(self, now=None):
        return {
            "instrument": "lab",
            "kids": self.kids,
            "title": "HOLOGRAM LAB",
            "orbs": [dict(o) for o in self.orbs],
            "camera": self.camera,
            "anaglyph": self.anaglyph,
            "view_name": self.camera.view,
            "touched": self.touched,
            "message": self.message,
            "depth_source": self.depth_source,
        }
