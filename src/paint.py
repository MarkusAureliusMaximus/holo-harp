"""Magic Wand. Point a finger to paint glowing light trails that sing.

Point (index out, other fingers curled) to paint. Pinch to change color.
Higher on the screen plays a higher note. Trails fade on their own, and
holding two open palms up for a second wipes the sky clean.
"""

import colorsys
import math

from src.hand_utils import INDEX_TIP, hand_ids, is_open_palm, is_pointing, pinch_of

PALETTE = [
    ("CYAN", (255, 230, 60)),
    ("PINK", (200, 90, 255)),
    ("GOLD", (60, 210, 255)),
    ("LIME", (90, 255, 140)),
    ("FIRE", (40, 120, 255)),
    ("RAINBOW", None),
]
SCALE = [261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33, 659.25, 783.99, 880.00]


class MagicPaint:
    def __init__(self, config=None):
        cfg = (config or {}).get("paint", {})
        self.fade_s = float(cfg.get("fade_seconds", 10))
        self.kids_fade_s = float(cfg.get("kids_fade_seconds", 6))
        self.max_points = int(cfg.get("max_points", 4000))
        self.kids = False
        self.strokes = []  # each: {"color_i", "points": [(x, y, t, hue)]}
        self.active = {}  # hand id -> stroke index
        self.color_i = {}
        self.pinching = {}
        self.last_note = {}
        self.palms_since = None
        self.width = 1280
        self.height = 720
        self.message = "Point one finger to paint"
        self.message_until = None
        self.hue = 0.0
        self.points_drawn = 0

    def set_audience(self, kids, now=0.0):
        self.kids = bool(kids)

    def clear(self, now):
        self.strokes = []
        self.active = {}
        self.message = "WHOOSH!"
        self.message_until = now + 0.8
        return [{"type": "whoosh", "pos": (self.width // 2, self.height // 2)}]

    def update(self, hands, width, height, now):
        self.width, self.height = max(1, int(width)), max(1, int(height))
        if self.message_until is None:
            self.message_until = now + 3.0
        elif self.message and now > self.message_until:
            self.message = ""
        events = []
        fade = self.kids_fade_s if self.kids else self.fade_s
        for stroke in self.strokes:
            stroke["points"] = [p for p in stroke["points"] if now - p[2] < fade]
        live = {id(s) for s in self.active.values()}
        self.strokes = [s for s in self.strokes if s["points"] or id(s) in live]

        ids = hand_ids(hands)
        palms = 0
        seen = set()
        for hand, hid in zip(hands, ids):
            lm = hand.get("landmarks") or []
            if len(lm) < 21:
                continue
            seen.add(hid)
            if is_open_palm(lm):
                palms += 1
            pinch = pinch_of(hand)
            if pinch and not self.pinching.get(hid, False):
                self.color_i[hid] = (self.color_i.get(hid, 0) + 1) % len(PALETTE)
                name = PALETTE[self.color_i[hid]][0]
                self.message = name
                self.message_until = now + 0.7
                events.append({"type": "pop", "pos": lm[INDEX_TIP][:2], "color": self._color(hid, now) or (255, 255, 255),
                               "size": 30, "name": "", "freq": 880.0})
            self.pinching[hid] = pinch
            if is_pointing(lm) and not pinch and not hand.get("predicted"):
                x, y = lm[INDEX_TIP][0], lm[INDEX_TIP][1]
                if hid not in self.active:
                    stroke = {"color_i": self.color_i.get(hid, 0), "points": []}
                    self.strokes.append(stroke)
                    self.active[hid] = stroke
                stroke = self.active[hid]
                pts = stroke["points"]
                if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) > 3:
                    self.hue = (self.hue + 4) % 180
                    pts.append((x, y, now, self.hue))
                    self.points_drawn += 1
                    events.extend(self._sing(hid, x, y, now))
                    if len(pts) % 3 == 0:
                        events.append({"type": "sparkle", "pos": (x, y), "color": self._stroke_color(stroke, self.hue)})
            else:
                self.active.pop(hid, None)
        for hid in list(self.active):
            if hid not in seen:
                self.active.pop(hid)

        if palms >= 2:
            if self.palms_since is None:
                self.palms_since = now
            elif now - self.palms_since > 1.0 and self.strokes:
                events.extend(self.clear(now))
                self.palms_since = None
        else:
            self.palms_since = None

        live = {id(s) for s in self.active.values()}
        self.strokes = [s for s in self.strokes if s["points"] or id(s) in live]
        total = sum(len(s["points"]) for s in self.strokes)
        while total > self.max_points and len(self.strokes) > 1:
            old = self.strokes.pop(0)
            total -= len(old["points"])
            self.active = {h: s for h, s in self.active.items() if s is not old}
        return events

    def _sing(self, hid, x, y, now):
        last = self.last_note.get(hid)
        gap = 0.16 if self.kids else 0.11
        if last and now - last[1] < gap:
            return []
        idx = int((1.0 - y / self.height) * (len(SCALE) - 1) + 0.5)
        idx = max(0, min(len(SCALE) - 1, idx))
        if last and last[0] == idx and now - last[1] < 0.5:
            return []
        self.last_note[hid] = (idx, now)
        return [{"type": "note", "freq": SCALE[idx], "velocity": 0.35}]

    def _color(self, hid, now):
        return PALETTE[self.color_i.get(hid, 0)][1]

    @staticmethod
    def _stroke_color(stroke, hue):
        color = PALETTE[stroke["color_i"]][1]
        if color is None:
            r, g, b = colorsys.hsv_to_rgb(hue / 180.0, 0.85, 1.0)
            return (int(b * 255), int(g * 255), int(r * 255))
        return color

    def view(self, now=None):
        fade = self.kids_fade_s if self.kids else self.fade_s
        strokes = []
        for stroke in self.strokes:
            pts = stroke["points"]
            if len(pts) < 1:
                continue
            drawn = []
            for x, y, t, hue in pts:
                life = 1.0 if now is None else max(0.0, 1.0 - (now - t) / fade)
                drawn.append((x, y, life, self._stroke_color(stroke, hue)))
            strokes.append(drawn)
        return {
            "instrument": "paint",
            "kids": self.kids,
            "title": "MAGIC WAND",
            "paint": strokes,
            "message": self.message,
            "notes_played": self.points_drawn,
            "wipe_progress": 0.0 if self.palms_since is None or now is None else min(1.0, now - self.palms_since),
        }
