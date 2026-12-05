"""Laser harp. A fingertip is the pick. Sweeps and pinches play notes."""

import math

import cv2
import numpy as np

from src.hand_utils import hand_ids, pinch_of

NOTE_FREQ = {
    "C4": 261.63,
    "D4": 293.66,
    "E4": 329.63,
    "F4": 349.23,
    "G4": 392.00,
    "A4": 440.00,
    "B4": 493.88,
    "C5": 523.25,
    "D5": 587.33,
    "E5": 659.25,
}

DEFAULT_NOTES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
# Kids get a pentatonic harp. Every note sounds good with every other note,
# so random swiping still makes music.
KIDS_NOTES = ["C4", "D4", "E4", "G4", "A4", "C5"]

# Melodies are public-domain. The synth writes the tones. No recordings are bundled.
SONGBOOK = [
    (
        "Twinkle",
        ["C4", "C4", "G4", "G4", "A4", "A4", "G4", "F4", "F4", "E4", "E4", "D4", "D4", "C4"],
    ),
    (
        "Ode to Joy",
        ["E4", "E4", "F4", "G4", "G4", "F4", "E4", "D4", "C4", "C4", "D4", "E4", "E4", "D4", "D4"],
    ),
    (
        "Scale",
        ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5", "B4", "A4", "G4", "F4", "E4", "D4", "C4"],
    ),
    (
        "Frere Jacques",
        ["C4", "D4", "E4", "C4", "C4", "D4", "E4", "C4", "E4", "F4", "G4", "E4", "F4", "G4"],
    ),
]

KIDS_SONGBOOK = [
    ("Hot Cross Buns", ["E4", "D4", "C4", "E4", "D4", "C4", "C4", "C4", "D4", "D4", "E4", "D4", "C4"]),
    ("Mary's Lamb", ["E4", "D4", "C4", "D4", "E4", "E4", "E4", "D4", "D4", "D4", "E4", "G4", "G4"]),
    ("Up and Down", ["C4", "D4", "E4", "G4", "A4", "C5", "A4", "G4", "E4", "D4", "C4"]),
]


def resolve_notes(names):
    notes = []
    for name in names:
        key = str(name).upper()
        if key not in NOTE_FREQ:
            known = ", ".join(NOTE_FREQ)
            raise ValueError(f"Unknown note {name}. Known notes: {known}")
        notes.append((key, NOTE_FREQ[key]))
    if not notes:
        raise ValueError("Harp needs at least one note")
    return notes


def _songs_for(notes, book=None):
    have = {name for name, _freq in notes}
    songs = [(title, seq) for title, seq in (book or SONGBOOK) if all(note in have for note in seq)]
    if songs:
        return songs
    scale = [name for name, _freq in notes]
    if len(scale) == 1:
        return [("Drone", scale * 4)]
    return [("Scale", scale + scale[-2:0:-1])]


def _string_color(index, count):
    t = 0 if count <= 1 else index / (count - 1)
    # BGR, cyan through magenta.
    blue = 255
    green = int(255 + (40 - 255) * t)
    red = int(40 + (255 - 40) * t)
    return (blue, green, red)


class Harp:
    def __init__(self, config=None):
        config = config or {}
        harp_cfg = config.get("harp", {})
        gesture_cfg = config.get("gestures", {})
        self.adult_notes = resolve_notes(harp_cfg.get("notes", DEFAULT_NOTES))
        self.kids_notes = resolve_notes(harp_cfg.get("kids_notes", KIDS_NOTES))
        self.kids = False
        self.pluck_radius = 48
        self.notes = self.adult_notes
        self.colors = [_string_color(i, len(self.notes)) for i in range(len(self.notes))]
        self.songs = _songs_for(self.notes)
        self.song_started = None
        self.last_clear = None
        self.cooldown_s = float(harp_cfg.get("cooldown", 0.16))
        self.min_sweep = float(harp_cfg.get("min_sweep", 8))
        self.max_gap_s = float(harp_cfg.get("max_gap", 0.25))
        self.pinch_threshold = float(gesture_cfg.get("pinch_threshold", 40))
        self.mode = "free"
        self.song_i = 0
        self.step = 0
        self.score = 0
        self.combo = 0
        self.best_combo = 0
        self.notes_played = 0
        self.message = "Sweep a fingertip across a string"
        self.message_until = None
        self.flash = {}
        self.ready_at = {}
        self.prev_x = {}
        self.prev_seen = {}
        self.pinching = {}
        self.xs = []
        self.y0 = 80
        self.y1 = 640
        self.width = 1280
        self.height = 720

    def set_audience(self, kids, now=0.0):
        """Kids: fewer, wider-spaced pentatonic strings, friendlier songs, no MISS penalty."""
        self.kids = bool(kids)
        self.notes = self.kids_notes if self.kids else self.adult_notes
        if self.kids:
            self.colors = [_rainbow(i, len(self.notes)) for i in range(len(self.notes))]
            self.songs = _songs_for(self.notes, KIDS_SONGBOOK)
            self.pluck_radius = 90
        else:
            self.colors = [_string_color(i, len(self.notes)) for i in range(len(self.notes))]
            self.songs = _songs_for(self.notes)
            self.pluck_radius = 48
        self.song_i = 0
        self.step = 0
        self.combo = 0
        self.flash.clear()
        self.ready_at.clear()
        self.xs = []
        self.layout(self.width, self.height)

    def layout(self, width, height):
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        count = len(self.notes)
        margin = max(48, int(self.width * 0.08))
        self.y0 = max(78, int(self.height * 0.16))
        self.y1 = int(self.height * 0.84)
        if count == 1:
            self.xs = [self.width // 2]
            return
        span = max(1, self.width - 2 * margin)
        self.xs = [int(margin + span * i / (count - 1)) for i in range(count)]

    def reset(self, now):
        self.score = 0
        self.combo = 0
        self.notes_played = 0
        self.step = 0
        self.flash.clear()
        self.message = "RESET"
        self.message_until = now + 0.8

    def free_play(self, now):
        self.mode = "free"
        self.message = "FREE PLAY"
        self.message_until = now + 1.2

    def challenge(self, now):
        if self.mode != "challenge":
            self.mode = "challenge"
            self.step = 0
            self.combo = 0
        else:
            self.song_i = (self.song_i + 1) % len(self.songs)
            self.step = 0
            self.combo = 0
        self.message = self.songs[self.song_i][0]
        self.message_until = now + 1.4

    def update(self, hands, width, height, now):
        self.layout(width, height)
        if self.message_until is None:
            self.message_until = now + 2.5
        elif self.message and now > self.message_until:
            self.message = ""
        self.flash = {index: until for index, until in self.flash.items() if until > now}

        events = []
        alive = set()
        for hand, hand_id in zip(hands, hand_ids(hands)):
            landmarks = hand.get("landmarks") or []
            if len(landmarks) < 21:
                continue
            alive.add(hand_id)

            index_tip = landmarks[8]
            ix, iy = int(index_tip[0]), int(index_tip[1])
            prev = self.prev_x.get(hand_id)
            gap = now - self.prev_seen.get(hand_id, now)
            swept = set()
            if prev is not None and gap <= self.max_gap_s and abs(ix - prev) >= self.min_sweep:
                swept_ids = self._strings_crossed(prev, ix)
                velocity = min(1.0, 0.35 + abs(ix - prev) / 180.0)
                if len(swept_ids) > 1:
                    velocity *= 0.75
                for string_index in swept_ids:
                    if self._cooled(hand_id, string_index, now):
                        events.append(self._pluck(hand_id, string_index, iy, velocity, now))
                        swept.add(string_index)

            is_pinch = pinch_of(hand, self.pinch_threshold)
            started_pinch = is_pinch and not self.pinching.get(hand_id, False)
            self.pinching[hand_id] = is_pinch
            if hand.get("poke") and self.xs:
                # Air press: push the fingertip toward the camera on a string.
                nearest = min(range(len(self.xs)), key=lambda i: abs(self.xs[i] - ix))
                if abs(self.xs[nearest] - ix) <= self.pluck_radius and nearest not in swept and self._cooled(hand_id, nearest, now):
                    events.append(self._pluck(hand_id, nearest, iy, 0.85, now))
                    swept.add(nearest)
            if started_pinch and self.xs:
                nearest = min(range(len(self.xs)), key=lambda i: abs(self.xs[i] - ix))
                if abs(self.xs[nearest] - ix) <= self.pluck_radius and nearest not in swept and self._cooled(hand_id, nearest, now):
                    events.append(self._pluck(hand_id, nearest, iy, 0.55, now))

            self.prev_x[hand_id] = ix
            self.prev_seen[hand_id] = now

        for hand_id in list(self.prev_x):
            if hand_id not in alive:
                self.prev_x.pop(hand_id, None)
                self.prev_seen.pop(hand_id, None)
                self.pinching.pop(hand_id, None)
        return events

    def _strings_crossed(self, prev_x, curr_x):
        low, high = (prev_x, curr_x) if prev_x < curr_x else (curr_x, prev_x)
        indexes = [i for i, x in enumerate(self.xs) if low <= x <= high]
        if curr_x < prev_x:
            indexes.reverse()
        if self.mode == "challenge" and len(indexes) > 1:
            if self.kids and self.songs:
                # Kids: if the right string is anywhere in the sweep, count it.
                target = self.songs[self.song_i][1][self.step]
                for i in indexes:
                    if self.notes[i][0] == target:
                        return [i]
            return [indexes[-1]]
        return indexes

    def _cooled(self, hand_id, index, now):
        return now >= self.ready_at.get((hand_id, index), 0)

    def _pluck(self, hand_id, index, iy, velocity, now):
        self.ready_at[(hand_id, index)] = now + self.cooldown_s
        name, freq = self.notes[index]
        self.notes_played += 1
        self.flash[index] = now + 0.28
        correct = True
        if self.mode == "challenge":
            song_name, sequence = self.songs[self.song_i]
            target = sequence[self.step]
            if name == target:
                self.combo += 1
                self.best_combo = max(self.best_combo, self.combo)
                self.score += 100 + (self.combo - 1) * 25
                self.step += 1
                if self.step >= len(sequence):
                    self.song_i = (self.song_i + 1) % len(self.songs)
                    self.step = 0
                    self.combo = 0
                    self.message = f"{song_name} CLEAR!" if not self.kids else f"YOU PLAYED {song_name.upper()}!"
                    self.message_until = now + 2.0
                    self.last_clear = song_name
            elif self.kids:
                # No penalty. The wrong note still sounds nice; the right string keeps glowing.
                correct = True
            else:
                correct = False
                self.combo = 0
                self.message = "MISS"
                self.message_until = now + 0.45
        return {
            "type": "pluck",
            "pos": (int(self.xs[index]), int(iy)),
            "name": name,
            "freq": freq,
            "velocity": float(velocity),
            "correct": correct,
            "color": self.colors[index],
            "hand": hand_id,
        }

    def view(self):
        target = ""
        if self.mode == "challenge" and self.songs:
            target = self.songs[self.song_i][1][self.step]
        if not self.xs:
            self.layout(self.width, self.height)
        strings = []
        for i, (name, freq) in enumerate(self.notes):
            strings.append(
                {
                    "x": self.xs[i],
                    "y0": self.y0,
                    "y1": self.y1,
                    "name": name,
                    "freq": freq,
                    "lit": i in self.flash,
                    "targeted": name == target,
                    "color": self.colors[i],
                }
            )
        title, sequence = self.songs[self.song_i]
        return {
            "instrument": "piano",
            "kids": self.kids,
            "title": "RAINBOW HARP" if self.kids else "HOLO HARP",
            "strings": strings,
            "mode": self.mode,
            "score": self.score,
            "combo": self.combo,
            "best_combo": self.best_combo,
            "notes_played": self.notes_played,
            "song": title,
            "step": self.step,
            "song_len": len(sequence),
            "target_name": target,
            "message": self.message,
        }


def _rainbow(index, count):
    hue = 0 if count <= 1 else int(150 * index / (count - 1))  # OpenCV hue 0..179
    pixel = np.uint8([[[hue, 220, 255]]])
    b, g, r = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(b), int(g), int(r))
