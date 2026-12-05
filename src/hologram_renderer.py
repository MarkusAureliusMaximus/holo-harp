"""Hologram renderer. Each game is drawn as its own picture over the dimmed camera.

v2: half-resolution bloom (about 4x cheaper), frame-rate independent
particles, bubbles, light paint, a touch-free menu, badge toasts, comet
trails on fingertips, a "show me your hands" helper, low-light and FPS
read-outs, and a bigger, friendlier look in kids mode.
"""

import math
import random
import time
from collections import deque

import cv2
import numpy as np

from src import view3d
from src.hand_tracker import draw_hand

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX


class HologramRenderer:
    def __init__(self, config=None):
        config = config or {}
        holo = config.get("hologram", {})
        self.particles = deque(maxlen=900)
        self.ripples = []
        self.floaters = []
        self.toasts = []
        self.spark_count = int(holo.get("particle_count", 18))
        self.bloom_scale = float(holo.get("bloom_scale", 0.5))
        self.trails_enabled = bool(holo.get("fingertip_trails", True))
        self.show_skeleton = bool(holo.get("show_skeleton", True))
        self.trails = {}
        self.flash = 0.0
        self.flash_color = (40, 40, 255)

    def clear(self):
        self.particles.clear()
        self.ripples.clear()
        self.floaters.clear()

    # --- effects -----------------------------------------------------------
    def toast(self, title, desc="", now=None, color=(60, 215, 255), badge=False):
        now = time.monotonic() if now is None else now
        self.toasts.append({"title": title, "desc": desc, "born": now, "color": color, "badge": badge})

    def update(self, events, dt=None):
        for event in events:
            kind = event.get("type")
            pos = event.get("pos")
            if kind == "pluck":
                color = event.get("color", (255, 255, 255))
                self._spawn_sparks(pos, count=self.spark_count, color=color)
                self._ripple(pos, color, 12, 18)
                self._floater(event.get("name", ""), pos,
                              (255, 255, 255) if event.get("correct", True) else (60, 60, 255))
            elif kind == "hint":
                self._floater(event.get("name", ""), pos, (120, 220, 255), scale=0.9)
            elif kind in ("pop", "snap"):
                color = event.get("color", (255, 255, 255))
                size = float(event.get("size", 40))
                self._spawn_sparks(pos, count=int(self.spark_count * 1.6), color=color, speed=(2.0, 7.0))
                self._ripple(pos, color, int(size * 0.6), 14, grow=6)
                if event.get("gold"):
                    self._spawn_sparks(pos, count=30, color=(60, 215, 255), speed=(3.0, 9.0))
                if event.get("name"):
                    self._floater(event["name"], pos, (255, 255, 255), scale=1.0)
            elif kind == "boom":
                self._spawn_sparks(pos, count=50, color=(40, 80, 255), speed=(3.0, 11.0))
                self._ripple(pos, (40, 60, 255), 20, 20, grow=9)
                self._floater(event.get("name", ""), pos, (60, 60, 255), scale=1.1)
                self.flash = 1.0
                self.flash_color = (40, 40, 255)
            elif kind == "sparkle":
                self._spawn_sparks(pos, count=3, color=event.get("color"), speed=(0.5, 2.5), life=(10, 22))
            elif kind == "whoosh":
                self.flash = 0.6
                self.flash_color = (255, 220, 140)
            elif kind == "start":
                self.flash = 0.5
                self.flash_color = (120, 255, 200)
        self._advance(1.0 if dt is None else max(0.2, min(3.0, dt * 60.0)))

    def _ripple(self, pos, color, r, life, grow=4):
        self.ripples.append({"x": int(pos[0]), "y": int(pos[1]), "r": r, "life": life, "max": life,
                             "color": color, "grow": grow})

    def _floater(self, text, pos, color, scale=0.6):
        if text:
            self.floaters.append({"text": str(text), "x": int(pos[0]) + 8, "y": int(pos[1]) - 12,
                                  "life": 28, "color": color, "scale": scale})

    def _spawn_sparks(self, pos, count=18, color=None, speed=(1.2, 5.0), life=(16, 36)):
        palette = [color, (0, 255, 200), (0, 220, 255), (180, 100, 255), (255, 180, 80)]
        palette = [item for item in palette if item]
        for _ in range(count):
            angle = random.uniform(0, 2 * np.pi)
            s = random.uniform(*speed)
            self.particles.append(
                {
                    "x": float(pos[0]),
                    "y": float(pos[1]),
                    "vx": np.cos(angle) * s,
                    "vy": np.sin(angle) * s,
                    "life": random.randint(*life),
                    "max": life[1],
                    "color": random.choice(palette),
                }
            )

    def _advance(self, k=1.0):
        alive = deque(maxlen=900)
        for p in self.particles:
            p["life"] -= k
            p["x"] += p["vx"] * k
            p["y"] += p["vy"] * k
            p["vy"] += 0.04 * k
            if p["life"] > 0:
                alive.append(p)
        self.particles = alive
        for ripple in self.ripples:
            ripple["r"] += ripple.get("grow", 4) * k
            ripple["life"] -= k
        self.ripples = [r for r in self.ripples if r["life"] > 0]
        for f in self.floaters:
            f["y"] -= 1.4 * k
            f["life"] -= k
        self.floaters = [f for f in self.floaters if f["life"] > 0]
        self.flash = max(0.0, self.flash - 0.06 * k)

    # --- main draw ---------------------------------------------------------
    def render(self, frame, view, hands=None, now=None):
        hands = hands or []
        now = time.monotonic() if now is None else now
        kids = bool(view.get("kids"))
        instrument = view.get("instrument")
        if instrument == "lab":
            dim = view3d.render(frame.shape[1], frame.shape[0], hands, view.get("orbs", []), view["camera"],
                                anaglyph=view.get("anaglyph", False), now=now)
            _picture_in_picture(dim, frame)
        elif instrument == "menu":
            dim = cv2.convertScaleAbs(frame, alpha=0.30, beta=6)
        else:
            dim = cv2.convertScaleAbs(frame, alpha=0.58 if kids else 0.48, beta=12 if kids else 10)
        glow = np.zeros_like(frame)
        sharp = dim
        height, width = frame.shape[:2]

        if instrument == "air":
            _draw_air_strings(glow, sharp, view.get("air_strings", []))
        elif instrument in ("bubbles", "depth"):
            _draw_bubbles(glow, sharp, view.get("bubbles", []), now, kids)
            if instrument == "depth":
                _draw_depth_gauge(sharp, view)
        elif instrument == "lab":
            pass
        elif instrument == "paint":
            _draw_paint(glow, sharp, view.get("paint", []))
        elif instrument == "menu":
            _draw_menu(glow, sharp, view, now)
        else:
            _draw_piano(glow, sharp, view.get("strings", []), now, kids)

        for ripple in self.ripples:
            alpha = max(0.2, ripple["life"] / float(ripple.get("max", 18)))
            color = tuple(int(c * alpha) for c in ripple["color"])
            cv2.circle(glow, (ripple["x"], ripple["y"]), int(ripple["r"]), color, 2, cv2.LINE_AA)

        for p in self.particles:
            alpha = max(0.2, p["life"] / float(p.get("max", 36)))
            color = tuple(int(c * alpha) for c in p["color"])
            cv2.circle(glow, (int(p["x"]), int(p["y"])), 3, color, -1, cv2.LINE_AA)

        if self.trails_enabled and instrument != "lab":
            self._draw_trails(glow, hands)
        for hand in hands:
            if hand.get("poke") and hand.get("landmarks"):
                tip = hand["landmarks"][8]
                self._ripple(tip, (80, 255, 255), 10, 14, grow=7)

        output = _bloom(sharp, glow, self.bloom_scale)

        if self.flash > 0:
            overlay = np.full_like(output, self.flash_color)
            output = cv2.addWeighted(output, 1.0, overlay, 0.25 * self.flash, 0)

        for f in self.floaters:
            scale = f.get("scale", 0.6) * (1.4 if kids else 1.0)
            cv2.putText(output, f["text"], (int(f["x"]), int(f["y"])), FONT, scale, f["color"],
                        2 if scale > 0.8 else 1, cv2.LINE_AA)

        if self.show_skeleton and instrument != "lab":
            for hand in hands:
                draw_hand(output, hand.get("landmarks") or [], dim=bool(hand.get("predicted")))
        if instrument != "lab":
            _draw_controllers(output, hands)
        if instrument == "menu":
            _draw_menu_text(output, view)
        else:
            _draw_hud(output, view)
        if view.get("home_progress") is not None:
            _draw_home(output, view)
        if view.get("intro"):
            _draw_intro(output, view["intro"], kids)
        if view.get("no_hands"):
            if instrument == "menu":
                _draw_hint_bar(output, "Raise a hand and hold a fingertip over a game")
            else:
                _draw_show_hands(output, now, kids)
        self._draw_toasts(output, now)
        if view.get("debug"):
            _draw_debug(output, view.get("debug"))
        return output

    def _draw_trails(self, glow, hands):
        live = set()
        for hand in hands:
            lm = hand.get("landmarks") or []
            if len(lm) < 21:
                continue
            hid = hand.get("id") or hand.get("label") or "hand"
            live.add(hid)
            trail = self.trails.setdefault(hid, deque(maxlen=14))
            trail.append(lm[8][:2])
        for hid in list(self.trails):
            if hid not in live:
                self.trails.pop(hid)
        for trail in self.trails.values():
            pts = list(trail)
            for i in range(1, len(pts)):
                a = i / len(pts)
                color = (int(255 * a), int(240 * a), int(120 * a))
                cv2.line(glow, pts[i - 1], pts[i], color, max(1, int(9 * a)), cv2.LINE_AA)

    def _draw_toasts(self, image, now):
        height, width = image.shape[:2]
        self.toasts = [t for t in self.toasts if now - t["born"] < 3.2]
        for i, t in enumerate(self.toasts[-3:]):
            age = now - t["born"]
            slide = min(1.0, age / 0.25) if age < 2.9 else max(0.0, (3.2 - age) / 0.3)
            w = int(min(560, width * 0.6))
            h = 70
            x0 = (width - w) // 2
            y0 = int(-h + slide * (h + 14)) + i * (h + 8)
            overlay = image.copy()
            cv2.rectangle(overlay, (x0, y0), (x0 + w, y0 + h), (40, 30, 20), -1)
            cv2.addWeighted(overlay, 0.75, image, 0.25, 0, dst=image)
            cv2.rectangle(image, (x0, y0), (x0 + w, y0 + h), t["color"], 2, cv2.LINE_AA)
            _star(image, (x0 + 36, y0 + h // 2), 18, t["color"])
            heading = ("BADGE: " + t["title"]) if t.get("badge") else t["title"]
            ty = y0 + 30 if t["desc"] else y0 + 44
            cv2.putText(image, heading, (x0 + 66, ty), FONT_BOLD, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(image, t["desc"], (x0 + 66, y0 + 56), FONT, 0.5, (210, 235, 225), 1, cv2.LINE_AA)


# --- helpers ------------------------------------------------------------------

def _bloom(sharp, glow, scale):
    if 0 < scale < 1.0:
        h, w = glow.shape[:2]
        small = cv2.resize(glow, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 8 * scale)
        blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        blurred = cv2.GaussianBlur(glow, (0, 0), 8)
    out = cv2.addWeighted(sharp, 1.0, blurred, 0.95, 0)
    # A thin crisp copy of the glow keeps strings sharp on top of the bloom.
    return cv2.add(out, (glow * 0.35).astype(np.uint8))


def _star(image, center, r, color):
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        rad = r if i % 2 == 0 else r * 0.45
        pts.append((int(center[0] + rad * math.cos(ang)), int(center[1] + rad * math.sin(ang))))
    cv2.fillPoly(image, [np.array(pts, np.int32)], color, cv2.LINE_AA)


def _draw_piano(glow, sharp, strings, now, kids):
    pulse = 0.5 + 0.5 * math.sin(now * 6.0)
    for string in strings:
        color = string["color"]
        if string["targeted"]:
            color = (40, 220, 255)
        if string["lit"]:
            color = tuple(min(255, int(c * 0.25 + 190)) for c in color)
        start = (int(string["x"]), int(string["y0"]))
        end = (int(string["x"]), int(string["y1"]))
        base = 14 if kids else 8
        thickness = base + 8 if string["lit"] or string["targeted"] else base
        if string["targeted"]:
            thickness += int(6 * pulse)
        cv2.line(glow, start, end, color, thickness, cv2.LINE_AA)
        cv2.line(sharp, start, end, color, 3 if kids else 2, cv2.LINE_AA)
        cv2.line(sharp, start, end, (255, 255, 255), 1, cv2.LINE_AA)
        label = string["name"]
        if string["targeted"]:
            label = f"[{label}]"
            # Bouncing arrow over the string to play next.
            ay = int(string["y0"]) - 18 - int(10 * pulse)
            ax = int(string["x"])
            cv2.fillPoly(sharp, [np.array([(ax - 12, ay - 16), (ax + 12, ay - 16), (ax, ay)], np.int32)],
                         (40, 220, 255), cv2.LINE_AA)
        scale = 0.7 if kids else 0.45
        size = cv2.getTextSize(label, FONT, scale, 1)[0]
        cv2.putText(sharp, label, (int(string["x"]) - size[0] // 2, int(string["y1"]) + 28),
                    FONT, scale, (240, 255, 255), 2 if kids else 1, cv2.LINE_AA)
    if len(strings) >= 2:
        bridge_y = int(strings[0]["y1"])
        cv2.line(glow, (int(strings[0]["x"]), bridge_y), (int(strings[-1]["x"]), bridge_y),
                 (255, 210, 140), 6, cv2.LINE_AA)


def _draw_air_strings(glow, sharp, strings):
    for string in strings:
        color = tuple(int(c) for c in string["color"])
        if string.get("lit"):
            color = tuple(min(255, int(c * 0.25 + 200)) for c in color)
        start = (int(string["ax"]), int(string["ay"]))
        end = (int(string["bx"]), int(string["by"]))
        thickness = 16 if string.get("lit") else 8
        cv2.line(glow, start, end, color, thickness, cv2.LINE_AA)
        cv2.line(sharp, start, end, color, 2, cv2.LINE_AA)
        cv2.line(sharp, start, end, (255, 255, 255), 1, cv2.LINE_AA)
        for point in (start, end):
            cv2.circle(glow, point, 12, color, -1, cv2.LINE_AA)
            cv2.circle(sharp, point, 5, (255, 255, 255), -1, cv2.LINE_AA)
        label = string["name"] + ("  ..." if string.get("draft") else "")
        midpoint = ((start[0] + end[0]) // 2 + 8, (start[1] + end[1]) // 2 - 12)
        cv2.putText(sharp, label, midpoint, FONT, 0.55, (245, 255, 255), 1, cv2.LINE_AA)


def _draw_bubbles(glow, sharp, bubbles, now, kids):
    for b in bubbles:
        c = (int(b["x"]), int(b["y"]))
        r = int(b["r"])
        color = tuple(int(v) for v in b["color"])
        if b["kind"] == "start":
            r = int(r * (1.0 + 0.06 * math.sin(now * 4)))
        cv2.circle(glow, c, r, color, 6, cv2.LINE_AA)
        cv2.circle(sharp, c, r, color, 2, cv2.LINE_AA)
        # Shine highlight makes it read as a bubble.
        cv2.ellipse(sharp, (c[0] - r // 3, c[1] - r // 3), (max(2, r // 4), max(1, r // 7)), -35, 0, 360,
                    (255, 255, 255), -1, cv2.LINE_AA)
        if b["kind"] == "bomb":
            cv2.line(sharp, (c[0] - r // 3, c[1] - r // 3), (c[0] + r // 3, c[1] + r // 3), (60, 60, 255), 3, cv2.LINE_AA)
            cv2.line(sharp, (c[0] + r // 3, c[1] - r // 3), (c[0] - r // 3, c[1] + r // 3), (60, 60, 255), 3, cv2.LINE_AA)
        elif b["kind"] == "gold":
            _star(glow, c, int(r * 0.5), (60, 215, 255))
            _star(sharp, c, int(r * 0.35), (120, 240, 255))
        elif b["kind"] == "start":
            text = "START"
            size = cv2.getTextSize(text, FONT_BOLD, 1.0, 2)[0]
            cv2.putText(sharp, text, (c[0] - size[0] // 2, c[1] + size[1] // 2), FONT_BOLD, 1.0,
                        (255, 255, 255), 2, cv2.LINE_AA)
        elif "layer" in b:
            # Depth bubbles: dots show the depth (1 = near).
            n = b["layer"] + 1
            for k in range(n):
                cv2.circle(sharp, (c[0] - (n - 1) * 7 + k * 14, c[1]), 4, (255, 255, 255), -1, cv2.LINE_AA)
        elif kids:
            name = b["note"][0][0]
            size = cv2.getTextSize(name, FONT_BOLD, 0.9, 2)[0]
            cv2.putText(sharp, name, (c[0] - size[0] // 2, c[1] + size[1] // 2), FONT_BOLD, 0.9,
                        (255, 255, 255), 2, cv2.LINE_AA)


def _picture_in_picture(canvas, frame):
    h, w = canvas.shape[:2]
    pw = w // 5
    ph = int(pw * frame.shape[0] / frame.shape[1])
    small = cv2.resize(frame, (pw, ph))
    x0, y0 = w - pw - 14, h - ph - 50
    canvas[y0:y0 + ph, x0:x0 + pw] = small
    cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (200, 255, 230), 1)


def _draw_depth_gauge(image, view):
    h, w = image.shape[:2]
    layers = view.get("layers", 3)
    colors = view.get("layer_colors", [])
    names = view.get("layer_names", [])
    x0, x1 = w - 46, w - 22
    y0, y1 = int(h * 0.2), int(h * 0.8)
    band = (y1 - y0) / float(layers)
    for i in range(layers):
        # Near at the bottom (closest to the player), far at the top.
        top = int(y1 - (i + 1) * band)
        bottom = int(y1 - i * band)
        color = colors[i] if i < len(colors) else (200, 200, 200)
        cv2.rectangle(image, (x0, top), (x1, bottom), color, 2)
        if i < len(names):
            size = cv2.getTextSize(names[i], FONT, 0.45, 1)[0]
            cv2.putText(image, names[i], (x0 - size[0] - 6, (top + bottom) // 2 + 5), FONT, 0.45, color, 1, cv2.LINE_AA)
    for fd in view.get("finger_depths", []):
        y = int(y1 - fd["pos"] * (y1 - y0))
        color = colors[fd["layer"]] if fd["layer"] < len(colors) else (255, 255, 255)
        cv2.fillPoly(image, [np.array([(x0 - 14, y - 9), (x0 - 2, y), (x0 - 14, y + 9)], np.int32)], color, cv2.LINE_AA)
        # Ring around the fingertip in the colour of its current depth.
        cv2.circle(image, (int(fd["x"]), int(fd["y"])), 22, color, 3, cv2.LINE_AA)
    rng = view.get("depth_range")
    if rng:
        cv2.putText(image, f"{rng[0]}-{rng[1]} mm", (x0 - 70, y1 + 24), FONT, 0.42, (200, 220, 210), 1, cv2.LINE_AA)


def _draw_paint(glow, sharp, strokes):
    for pts in strokes:
        if len(pts) == 1:
            x, y, life, color = pts[0]
            cv2.circle(glow, (x, y), 6, tuple(int(c * life) for c in color), -1, cv2.LINE_AA)
            continue
        for i in range(1, len(pts)):
            x0, y0, _l0, _c0 = pts[i - 1]
            x1, y1, life, color = pts[i]
            col = tuple(int(c * life) for c in color)
            cv2.line(glow, (x0, y0), (x1, y1), col, max(2, int(14 * life)), cv2.LINE_AA)
            cv2.line(sharp, (x0, y0), (x1, y1), tuple(int(200 * life + c * 0.2) for c in color),
                     max(1, int(3 * life)), cv2.LINE_AA)


def _draw_menu(glow, sharp, view, now):
    for b in view.get("buttons", []):
        x0, y0, x1, y1 = b["rect"]
        color = b["color"]
        thick = 6 if b["hover"] else 3
        cv2.rectangle(glow, (x0, y0), (x1, y1), color, thick + 4, cv2.LINE_AA)
        cv2.rectangle(sharp, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
        if b["progress"] > 0:
            fill_w = int((x1 - x0) * b["progress"])
            overlay = sharp.copy()
            cv2.rectangle(overlay, (x0, y0), (x0 + fill_w, y1), color, -1)
            cv2.addWeighted(overlay, 0.35, sharp, 0.65, 0, dst=sharp)


def _draw_menu_text(image, view):
    height, width = image.shape[:2]
    s = max(0.6, width / 1280.0)
    title = view.get("title", "HOLO PLAYGROUND")
    size = cv2.getTextSize(title, FONT_BOLD, 1.4 * s, 2)[0]
    cv2.putText(image, title, ((width - size[0]) // 2, int(height * 0.12)), FONT_BOLD, 1.4 * s,
                (200, 255, 235), 2, cv2.LINE_AA)
    sub = "Hold a finger over a game to start" if view.get("kids") else \
        "Hover a fingertip over a game, or air-press it (or press 1-6).  K = kids mode"
    size = cv2.getTextSize(sub, FONT, 0.6 * s, 1)[0]
    cv2.putText(image, sub, ((width - size[0]) // 2, int(height * 0.17)), FONT, 0.6 * s,
                (210, 235, 225), 1, cv2.LINE_AA)
    for i, b in enumerate(view.get("buttons", [])):
        x0, y0, x1, y1 = b["rect"]
        big = 1.0 * s if b["id"] not in ("toggle_kids", "calibrate") else 0.75 * s
        label = b["label"] if b["id"] in ("toggle_kids", "calibrate") else f"{i + 1}  {b['label']}"
        size = cv2.getTextSize(label, FONT_BOLD, big, 2)[0]
        cy = (y0 + y1) // 2
        cv2.putText(image, label, ((x0 + x1 - size[0]) // 2, cy - 4), FONT_BOLD, big, (255, 255, 255), 2, cv2.LINE_AA)
        size = cv2.getTextSize(b["sub"], FONT, 0.55 * s, 1)[0]
        cv2.putText(image, b["sub"], ((x0 + x1 - size[0]) // 2, cy + int(28 * s)), FONT, 0.55 * s,
                    (220, 240, 235), 1, cv2.LINE_AA)
    badges = view.get("badges")
    if badges is not None:
        text = f"badges {badges[0]}/{badges[1]}"
        cv2.putText(image, text, (16, height - 18), FONT, 0.55, (190, 230, 255), 1, cv2.LINE_AA)


def _draw_controllers(image, hands):
    for hand in hands:
        landmarks = hand.get("landmarks") or []
        if len(landmarks) < 21:
            continue
        thumb = landmarks[4][:2]
        index = landmarks[8][:2]
        ring = (120, 255, 255) if hand.get("pinch") else (255, 255, 255)
        cv2.circle(image, index, 16, ring, 2 if hand.get("pinch") else 1, cv2.LINE_AA)
        cv2.circle(image, index, 5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, thumb, 4, (80, 180, 255), -1, cv2.LINE_AA)


def _draw_home(image, view):
    height, width = image.shape[:2]
    r = max(28, int(min(width, height) * 0.055))
    c = (r + 12, int(height * 0.13) + r)
    cv2.circle(image, c, r, (200, 255, 230), 1, cv2.LINE_AA)
    # little house
    s = r * 0.45
    roof = np.array([(c[0] - s, c[1]), (c[0], c[1] - s), (c[0] + s, c[1])], np.int32)
    cv2.polylines(image, [roof], False, (200, 255, 230), 2, cv2.LINE_AA)
    cv2.rectangle(image, (int(c[0] - s * 0.7), int(c[1])), (int(c[0] + s * 0.7), int(c[1] + s * 0.8)),
                  (200, 255, 230), 2, cv2.LINE_AA)
    p = view.get("home_progress") or 0.0
    if p > 0:
        cv2.ellipse(image, c, (r + 4, r + 4), -90, 0, int(360 * p), (60, 255, 255), 4, cv2.LINE_AA)


def _draw_intro(image, intro, kids):
    lines, alpha = intro
    if alpha <= 0:
        return
    height, width = image.shape[:2]
    s = (1.25 if kids else 1.0) * max(0.6, width / 1280.0)
    box_h = int((50 + 44 * len(lines)) * s)
    box_w = int(width * 0.7)
    x0 = (width - box_w) // 2
    y0 = int(height * 0.58)
    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (40, 25, 15), -1)
    cv2.addWeighted(overlay, 0.7 * alpha, image, 1 - 0.7 * alpha, 0, dst=image)
    for i, line in enumerate(lines):
        scale = 0.75 * s
        size = cv2.getTextSize(line, FONT, scale, 2)[0]
        col = tuple(int(c * alpha) for c in (255, 255, 255))
        cv2.putText(image, line, ((width - size[0]) // 2, y0 + int((44 + 44 * i) * s)), FONT, scale, col, 2, cv2.LINE_AA)


def _draw_show_hands(image, now, kids):
    height, width = image.shape[:2]
    s = max(0.6, width / 1280.0)
    cx, cy = width // 2, int(height * 0.45)
    wave = math.sin(now * 5.0) * 0.35
    color = (120, 255, 220)
    # Simple waving hand: palm circle and five fingers.
    cv2.circle(image, (cx, cy), int(46 * s), color, 3, cv2.LINE_AA)
    for i, ang in enumerate((-60, -25, 0, 25, 55)):
        a = math.radians(ang - 90) + wave
        length = (70 if i else 55) * s
        p0 = (int(cx + 40 * s * math.cos(a)), int(cy + 40 * s * math.sin(a)))
        p1 = (int(cx + (40 * s + length) * math.cos(a)), int(cy + (40 * s + length) * math.sin(a)))
        cv2.line(image, p0, p1, color, 8, cv2.LINE_AA)
    text = "SHOW ME YOUR HANDS!" if kids else "Raise your hands so the camera can see them"
    size = cv2.getTextSize(text, FONT_BOLD, 1.0 * s, 2)[0]
    cv2.putText(image, text, ((width - size[0]) // 2, cy + int(150 * s)), FONT_BOLD, 1.0 * s, (255, 255, 255), 2, cv2.LINE_AA)
    tip = "Tip: face a lamp or window, and stand an arm's length away"
    size = cv2.getTextSize(tip, FONT, 0.55 * s, 1)[0]
    cv2.putText(image, tip, ((width - size[0]) // 2, cy + int(185 * s)), FONT, 0.55 * s, (200, 230, 220), 1, cv2.LINE_AA)


def _draw_hint_bar(image, text):
    height, width = image.shape[:2]
    s = max(0.6, width / 1280.0)
    size = cv2.getTextSize(text, FONT_BOLD, 0.7 * s, 1)[0]
    y = int(height * 0.79)
    cv2.putText(image, text, ((width - size[0]) // 2, y), FONT_BOLD, 0.7 * s, (120, 255, 220), 1, cv2.LINE_AA)


def _draw_debug(image, debug):
    height, width = image.shape[:2]
    lines = [f"{k} {v}" for k, v in debug.items()]
    for i, line in enumerate(lines):
        cv2.putText(image, line, (width - 260, 92 + 20 * i), FONT, 0.5, (120, 255, 120), 1, cv2.LINE_AA)


def _draw_hud(image, view):
    height, width = image.shape[:2]
    kids = bool(view.get("kids"))
    s = max(0.6, width / 1280.0) * (1.2 if kids else 1.0)
    instrument = view.get("instrument")
    air = instrument == "air"
    title = view.get("title") or ("AIR STRINGS" if air else "HOLO HARP")
    cv2.putText(image, title, (16, 34), FONT_BOLD, 0.85 * s, (190, 255, 230), 2, cv2.LINE_AA)
    if air:
        mode_line = f"DRAW    notes {view.get('notes_played', 0)}    strings stay until you clear them"
    elif instrument == "bubbles":
        tl = view.get("time_left")
        mode_line = f"TIME {int(math.ceil(tl))}" if tl is not None else ""
        if view.get("high") is not None and not kids:
            mode_line += f"    BEST {view['high']}"
    elif instrument == "paint":
        mode_line = "point to paint   pinch = new color   two open hands = wipe"
    elif instrument == "depth":
        tl = view.get("time_left")
        mode_line = f"TIME {int(math.ceil(tl))}" if tl is not None else ""
        if view.get("high") is not None and not kids:
            mode_line += f"    BEST {view['high']}"
    elif instrument == "lab":
        mode_line = (f"view {view.get('view_name', '')}   orbs touched {view.get('touched', 0)}"
                     + ("   RED/CYAN 3D" if view.get("anaglyph") else ""))
    elif view.get("mode") == "challenge":
        mode_line = (
            f"SONG  {view.get('song', '')}  "
            f"{view.get('step', 0) + 1}/{view.get('song_len', 0)}  "
            f"play {view.get('target_name', '')}"
        )
    else:
        mode_line = f"FREE PLAY    notes {view.get('notes_played', 0)}"
    cv2.putText(image, mode_line, (16, int(34 + 30 * s)), FONT, 0.55 * s, (210, 235, 225), 1, cv2.LINE_AA)

    if air:
        score = f"STRINGS {view.get('string_count', 0)}"
    elif instrument == "bubbles":
        score = f"POPPED {view.get('popped', 0)}" if kids else f"SCORE {view.get('score', 0)}   COMBO x{view.get('combo', 0)}"
    elif instrument == "paint":
        score = ""
    elif instrument == "lab":
        score = f"ORBS {view.get('touched', 0)}"
    elif instrument == "depth":
        score = f"POPPED {view.get('popped', 0)}" if kids else f"SCORE {view.get('score', 0)}   COMBO x{view.get('combo', 0)}"
    elif kids and view.get("mode") != "challenge":
        score = f"NOTES {view.get('notes_played', 0)}"
    else:
        score = f"SCORE {view.get('score', 0)}   COMBO x{view.get('combo', 0)}"
    if score:
        size = cv2.getTextSize(score, FONT, 0.6 * s, 1)[0]
        cv2.putText(image, score, (width - size[0] - 16, 34), FONT, 0.6 * s, (210, 245, 255), 1, cv2.LINE_AA)
    if view.get("audio") is False:
        cv2.putText(image, "AUDIO OFF", (width - 150, 62), FONT, 0.55, (80, 80, 255), 1, cv2.LINE_AA)
    else:
        volume = view.get("volume")
        if volume is not None:
            label = f"VOL {int(round(volume * 100))}"
            vol_size = cv2.getTextSize(label, FONT, 0.55, 1)[0]
            cv2.putText(image, label, (width - vol_size[0] - 16, 62), FONT, 0.55, (210, 235, 225), 1, cv2.LINE_AA)
    status = view.get("depth_status")
    if status:
        if view.get("poke_on"):
            status += "   air press on"
        size = cv2.getTextSize(status, FONT, 0.45, 1)[0]
        cv2.putText(image, status, (width - size[0] - 16, height - 66), FONT, 0.45, (200, 230, 255), 1, cv2.LINE_AA)
    light = view.get("light")
    if light:
        cv2.putText(image, light, (width - 330, height - 44), FONT, 0.5, (80, 200, 255), 1, cv2.LINE_AA)

    message = view.get("message") or ""
    if message:
        ms = 1.0 * s * (1.2 if kids else 1.0)
        size = cv2.getTextSize(message, FONT_BOLD, ms, 2)[0]
        org = ((width - size[0]) // 2, int(height * 0.42))
        cv2.putText(image, message, (org[0] + 2, org[1] + 2), FONT_BOLD, ms, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, message, org, FONT_BOLD, ms, (255, 255, 255), 2, cv2.LINE_AA)

    help_line = view.get("help")
    if help_line is None:
        if air:
            help_line = "pinch-drag a string   pinch an end to tune   other finger plucks   z undo   c clear   m menu   q quit"
        elif instrument == "bubbles":
            help_line = "pop bubbles with your finger   g restart   m menu   k kids   q quit"
        elif instrument == "paint":
            help_line = "point to paint   pinch for colors   c clear   m menu   q quit"
        elif instrument == "depth":
            help_line = "pop bubbles at their depth (watch the gauge)   g restart   m menu   k kids   q quit"
        elif instrument == "lab":
            help_line = "touch the orbs   v camera angle   a red/cyan 3D   s 3D setup   m menu   q quit"
        else:
            help_line = "sweep to pluck   g song   f free   t sound   m menu   k kids   -/= volume   q quit"
    scale = 0.42 if width < 1000 else 0.48
    cv2.putText(image, help_line, (16, height - 18), FONT, scale, (190, 210, 200), 1, cv2.LINE_AA)
