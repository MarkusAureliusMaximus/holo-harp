"""Touch-free menu. Hold a fingertip over a button to press it.

Kids do not need the keyboard at all: hover, watch the ring fill, done.
"""

import math

from src.hand_utils import INDEX_TIP

GAMES = [
    ("harp", "HOLO HARP", "sweep strings, play songs", (255, 220, 90)),
    ("air", "AIR STRINGS", "two-hand pinch makes a string", (255, 120, 220)),
    ("bubbles", "BUBBLE POP", "pop musical bubbles", (90, 230, 255)),
    ("paint", "MAGIC WAND", "paint with light", (120, 255, 140)),
    ("depth", "DEPTH BUBBLES", "reach near and far", (255, 160, 90)),
    ("lab", "HOLOGRAM LAB", "your hands in 3D", (200, 120, 255)),
]


class DwellButton:
    def __init__(self, button_id, label, sub, color, rect):
        self.id = button_id
        self.label = label
        self.sub = sub
        self.color = color
        self.rect = rect  # normalised x0, y0, x1, y1
        self.progress = 0.0
        self.hover = False

    def pixel_rect(self, width, height):
        x0, y0, x1, y1 = self.rect
        return int(x0 * width), int(y0 * height), int(x1 * width), int(y1 * height)

    def contains(self, point, width, height):
        x0, y0, x1, y1 = self.pixel_rect(width, height)
        return x0 <= point[0] <= x1 and y0 <= point[1] <= y1


class DwellMenu:
    def __init__(self, dwell_s=1.1):
        self.dwell_s = dwell_s
        self.stereo_label = None
        self.buttons = []
        self.last_t = None
        self.cooldown_until = 0.0
        self.width = 1280
        self.height = 720
        self.layout_main(kids=False)

    def layout_main(self, kids, stereo_label=None):
        self.buttons = []
        cols = 3
        for i, (gid, label, sub, color) in enumerate(GAMES):
            c, r = i % cols, i // cols
            x0 = 0.05 + c * 0.31
            y0 = 0.22 + r * 0.29
            self.buttons.append(DwellButton(gid, label, sub, color, (x0, y0, x0 + 0.28, y0 + 0.25)))
        label = "KIDS MODE: ON" if kids else "KIDS MODE: OFF"
        sub = "tap for grown-up mode" if kids else "big buttons, easy songs"
        if stereo_label:
            self.buttons.append(DwellButton("toggle_kids", label, sub, (200, 200, 255), (0.10, 0.82, 0.47, 0.95)))
            self.buttons.append(DwellButton("calibrate", stereo_label, "two-camera 3D setup", (120, 255, 255),
                                            (0.53, 0.82, 0.90, 0.95)))
        else:
            self.buttons.append(DwellButton("toggle_kids", label, sub, (200, 200, 255), (0.30, 0.82, 0.70, 0.95)))

    def arm(self, now, delay=0.8):
        """Ignore hovering for a moment after the menu opens so nothing fires by accident."""
        self.cooldown_until = now + delay
        for b in self.buttons:
            b.progress = 0.0

    def update(self, hands, width, height, now):
        self.width, self.height = width, height
        dt = 0.0 if self.last_t is None else max(0.0, min(0.1, now - self.last_t))
        self.last_t = now
        tips = []
        pokes = []
        for hand in hands:
            lm = hand.get("landmarks") or []
            if len(lm) >= 21 and not hand.get("predicted"):
                tips.append(lm[INDEX_TIP][:2])
                if hand.get("poke"):
                    pokes.append(lm[INDEX_TIP][:2])
        chosen = None
        if pokes and now >= self.cooldown_until:
            # Air press on a button picks it straight away.
            for b in self.buttons:
                if any(b.contains(t, width, height) for t in pokes):
                    b.progress = 1.0
                    self.arm(now)
                    return b.id
        for b in self.buttons:
            b.hover = any(b.contains(t, width, height) for t in tips)
            if b.hover and now >= self.cooldown_until:
                b.progress = min(1.0, b.progress + dt / self.dwell_s)
            else:
                b.progress = max(0.0, b.progress - dt * 2.0)
            if b.progress >= 1.0 and chosen is None:
                chosen = b.id
        if chosen:
            self.arm(now)
        return chosen

    def view(self):
        return [
            {
                "id": b.id,
                "label": b.label,
                "sub": b.sub,
                "color": b.color,
                "rect": b.pixel_rect(self.width, self.height),
                "progress": b.progress,
                "hover": b.hover,
            }
            for b in self.buttons
        ]


class HomeCorner:
    """Small HOME button in the top-left corner of every game. Hold to go back."""

    def __init__(self, dwell_s=1.4):
        self.dwell_s = dwell_s
        self.progress = 0.0
        self.last_t = None
        self.armed_at = 0.0

    def arm(self, now):
        self.progress = 0.0
        self.armed_at = now + 1.0

    def center_radius(self, width, height):
        r = max(28, int(min(width, height) * 0.055))
        return (r + 12, int(height * 0.13) + r), r

    def update(self, hands, width, height, now):
        dt = 0.0 if self.last_t is None else max(0.0, min(0.1, now - self.last_t))
        self.last_t = now
        (cx, cy), r = self.center_radius(width, height)
        hover = False
        for hand in hands:
            lm = hand.get("landmarks") or []
            if len(lm) >= 21 and not hand.get("predicted"):
                x, y = lm[INDEX_TIP][:2]
                hover = hover or math.hypot(x - cx, y - cy) <= r
        if hover and now >= self.armed_at:
            self.progress = min(1.0, self.progress + dt / self.dwell_s)
        else:
            self.progress = max(0.0, self.progress - dt * 2.0)
        if self.progress >= 1.0:
            self.arm(now)
            return True
        return False
