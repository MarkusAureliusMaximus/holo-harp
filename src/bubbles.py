"""Bubble Pop. Musical bubbles float up; touch them to pop them.

Kids: big slow bubbles, any fingertip pops, no bombs, no timer pressure.
Adults: smaller faster bubbles, only the index fingertip pops, red bombs
cost points and the combo, golden bubbles are worth extra, 60 s rounds.
"""

import math
import random

from src.hand_utils import FINGERTIPS, INDEX_TIP

# C major pentatonic across two octaves. Any order sounds musical.
PENTA = [
    ("C4", 261.63), ("D4", 293.66), ("E4", 329.63), ("G4", 392.00), ("A4", 440.00),
    ("C5", 523.25), ("D5", 587.33), ("E5", 659.25), ("G5", 783.99), ("A5", 880.00),
]

COLORS = [
    (255, 120, 80), (255, 220, 60), (120, 255, 120), (60, 230, 255),
    (80, 140, 255), (220, 100, 255), (255, 90, 200),
]


class BubbleGame:
    def __init__(self, config=None, seed=None):
        cfg = (config or {}).get("bubbles", {})
        self.round_s = float(cfg.get("round_seconds", 60))
        self.kids_round_s = float(cfg.get("kids_round_seconds", 90))
        self.rng = random.Random(seed)
        self.kids = False
        self.width = 1280
        self.height = 720
        self.bubbles = []
        self.state = "ready"  # ready, playing, over
        self.score = 0
        self.combo = 0
        self.best_combo = 0
        self.popped = 0
        self.ends_at = None
        self.next_spawn = 0.0
        self.last_t = None
        self.message = "Touch a bubble to start"
        self.message_until = None
        self.ready_at = 0.0
        self.new_high = False

    # --- setup --------------------------------------------------------------
    def set_audience(self, kids, now=0.0):
        self.kids = bool(kids)
        self.reset(now)

    def reset(self, now):
        self.bubbles = []
        self.state = "ready"
        self.score = 0
        self.combo = 0
        self.best_combo = 0
        self.popped = 0
        self.ends_at = None
        self.message = "Touch the big bubble to start!" if self.kids else "Pop the bubble to start"
        self.message_until = now + 999
        self.ready_at = now + 0.6
        self.new_high = False
        self._spawn_start_bubble()

    def _spawn_start_bubble(self):
        self.bubbles = [
            {
                "x": self.width / 2,
                "y": self.height / 2,
                "r": 90 if self.kids else 70,
                "vy": 0.0,
                "wobble": 0.0,
                "kind": "start",
                "note": PENTA[5],
                "color": (255, 255, 120),
                "born": 0.0,
            }
        ]

    def start(self, now):
        self.state = "playing"
        self.score = 0
        self.combo = 0
        self.popped = 0
        self.bubbles = []
        self.ends_at = now + (self.kids_round_s if self.kids else self.round_s)
        self.next_spawn = now
        self.message = "GO!"
        self.message_until = now + 1.0

    # --- tuning -------------------------------------------------------------
    def _difficulty(self, now):
        if self.ends_at is None:
            return 0.0
        total = self.kids_round_s if self.kids else self.round_s
        return min(1.0, max(0.0, 1.0 - (self.ends_at - now) / total))

    def _spawn(self, now):
        d = self._difficulty(now)
        scale = min(self.width, self.height) / 720.0
        if self.kids:
            r = self.rng.uniform(55, 80) * scale
            speed = self.rng.uniform(55, 85) * scale
            kind = "gold" if self.rng.random() < 0.08 else "note"
        else:
            r = self.rng.uniform(32, 52) * scale * (1.0 - 0.25 * d)
            speed = self.rng.uniform(90, 150) * scale * (1.0 + 0.9 * d)
            roll = self.rng.random()
            kind = "bomb" if roll < 0.10 + 0.08 * d else "gold" if roll > 0.94 else "note"
        x = self.rng.uniform(r + 20, self.width - r - 20)
        # Left side is low, right side is high, like a piano.
        note = PENTA[min(len(PENTA) - 1, int(x / self.width * len(PENTA)))]
        color = (40, 40, 255) if kind == "bomb" else (60, 215, 255) if kind == "gold" else self.rng.choice(COLORS)
        self.bubbles.append(
            {
                "x": x,
                "y": self.height + r,
                "r": r,
                "vy": -speed,
                "wobble": self.rng.uniform(0, math.tau),
                "kind": kind,
                "note": note,
                "color": color,
                "born": now,
            }
        )

    def _spawn_gap(self, now):
        d = self._difficulty(now)
        if self.kids:
            return self.rng.uniform(0.9, 1.4)
        return self.rng.uniform(0.45, 0.8) * (1.0 - 0.45 * d)

    # --- frame update -------------------------------------------------------
    def update(self, hands, width, height, now):
        self.width, self.height = max(1, int(width)), max(1, int(height))
        dt = 0.0 if self.last_t is None else max(0.0, min(0.1, now - self.last_t))
        self.last_t = now
        if self.message_until is not None and now > self.message_until and self.state == "playing":
            self.message = ""
        events = []

        if self.state == "playing":
            if now >= self.next_spawn:
                self._spawn(now)
                self.next_spawn = now + self._spawn_gap(now)
            if now >= self.ends_at:
                self.state = "over"
                self.message = f"TIME! {self.popped} bubbles" if self.kids else f"TIME!  SCORE {self.score}"
                self.message_until = now + 999
                self.ready_at = now + 2.5
                self.bubbles = []
                events.append({"type": "round_over", "score": self.score, "popped": self.popped,
                               "best_combo": self.best_combo})
                return events
        elif self.state == "over" and now >= self.ready_at and not self.bubbles:
            self._spawn_start_bubble()
            self.message = (f"{self.popped} bubbles! Touch to play again" if self.kids
                            else f"SCORE {self.score}  -  pop to play again")

        for b in self.bubbles:
            b["y"] += b["vy"] * dt
            b["wobble"] += dt * 2.0
            b["x"] += math.sin(b["wobble"]) * 20.0 * dt
        escaped = [b for b in self.bubbles if b["y"] < -b["r"]]
        self.bubbles = [b for b in self.bubbles if b["y"] >= -b["r"]]
        for b in escaped:
            if b["kind"] in ("note", "gold") and not self.kids:
                self.combo = 0

        if now < self.ready_at:
            return events
        tips = self._fingertips(hands)
        remaining = []
        for b in self.bubbles:
            if not self._hit(b, tips, now, events):
                remaining.append(b)
                continue
            events.extend(self._pop(b, now))
        self.bubbles = remaining
        if any(e["type"] == "start" for e in events):
            self.start(now)
        return events

    def _fingertips(self, hands):
        """List of (x, y, hand) for every fingertip that can pop."""
        tips = []
        for hand in hands:
            lm = hand.get("landmarks") or []
            if len(lm) < 21:
                continue
            ids = FINGERTIPS if self.kids else (INDEX_TIP,)
            tips.extend((lm[i][0], lm[i][1], hand) for i in ids)
        return tips

    def _hit(self, b, tips, now, events):
        return any(math.hypot(tx - b["x"], ty - b["y"]) <= b["r"] * 1.05 for tx, ty, _hand in tips)

    def _pop(self, b, now):
        name, freq = b["note"]
        pos = (int(b["x"]), int(b["y"]))
        if b["kind"] == "start":
            return [{"type": "start", "pos": pos},
                    {"type": "pop", "pos": pos, "color": b["color"], "size": b["r"], "name": "", "freq": freq}]
        if b["kind"] == "bomb":
            self.combo = 0
            self.score = max(0, self.score - 150)
            return [{"type": "boom", "pos": pos, "color": b["color"], "size": b["r"], "name": "-150"}]
        self.combo += 1
        self.best_combo = max(self.best_combo, self.combo)
        self.popped += 1
        gain = (300 if b["kind"] == "gold" else 100) + 10 * (self.combo - 1)
        self.score += gain
        label = name if self.kids else f"+{gain}"
        return [{"type": "pop", "pos": pos, "color": b["color"], "size": b["r"], "name": label,
                 "freq": freq, "gold": b["kind"] == "gold", "combo": self.combo}]

    def view(self, now=None):
        time_left = None
        if self.state == "playing" and self.ends_at is not None and now is not None:
            time_left = max(0.0, self.ends_at - now)
        return {
            "instrument": "bubbles",
            "kids": self.kids,
            "title": "BUBBLE POP",
            "bubbles": [dict(b) for b in self.bubbles],
            "state": self.state,
            "score": self.score,
            "combo": self.combo,
            "popped": self.popped,
            "time_left": time_left,
            "message": self.message,
        }
