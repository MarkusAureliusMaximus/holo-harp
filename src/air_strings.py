"""Air-drawn strings. Separate from the piano harp.

Pinch with BOTH hands at once to stretch a new string between them (v3: a
single pinch no longer makes a string, so a stray pinch can't litter the
screen). Pinch either end of a string and pull to change its length.
Push that end onto the other end to snap the string away. An open
fingertip plucks a string, and so does an air press (poke) next to it.
"""

import math

from src.hand_utils import hand_ids, pinch_of

SHORT_PX = 48.0
LONG_PX = 560.0
HIGH_HZ = 1046.50  # C6
LOW_HZ = 130.81  # C3
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def tone_for_length(length):
    """Short strings are high and yellow. Long strings are low and violet."""
    span = LONG_PX - SHORT_PX
    blend = min(1.0, max(0.0, (float(length) - SHORT_PX) / span))
    freq = HIGH_HZ * ((LOW_HZ / HIGH_HZ) ** blend)
    midi = int(round(69 + 12 * math.log2(freq / 440.0)))
    name = f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"
    color = (
        int(30 + 190 * blend),
        int(245 * (1.0 - blend) + 40 * blend),
        int(255 * (1.0 - blend) + 210 * blend),
    )
    return freq, name, color


def _length(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _dist_to_segment(point, start, end):
    px, py = point
    ax, ay = start
    bx, by = end
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 1.0:
        return math.hypot(px - ax, py - ay)
    along = ((px - ax) * dx + (py - ay) * dy) / length_sq
    along = max(0.0, min(1.0, along))
    return math.hypot(px - (ax + along * dx), py - (ay + along * dy))


def _segments_cross(p1, p2, p3, p4):
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    return ccw(p1, p3, p4) != ccw(p2, p3, p4) and ccw(p1, p2, p3) != ccw(p1, p2, p4)


class AirStrings:
    def __init__(self, config=None):
        config = config or {}
        air_cfg = config.get("air", {})
        gesture_cfg = config.get("gestures", {})
        self.max_strings = int(air_cfg.get("max_strings", 12))
        self.min_length = float(air_cfg.get("min_length", 48))
        self.grab_radius = float(air_cfg.get("grab_radius", 58))
        self.pinch_threshold = float(gesture_cfg.get("pinch_threshold", 40))
        self.cooldown_s = float(air_cfg.get("cooldown", 0.18))
        self.require_two_hands = bool(air_cfg.get("require_two_hands", True))
        self.snap_length = float(air_cfg.get("snap_length", 30))
        self.free_pinch = {}  # hand id -> (time, position) for pinches waiting for a partner
        self.strings = []
        self.draft = None
        self.grabs = {}
        self.pinching = {}
        self.prev_index = {}
        self.prev_seen = {}
        self.ready_at = {}
        self.flash = {}
        self.notes_played = 0
        self.message = "Pinch and drag to grow a string"
        self.message_until = None
        self._next_id = 1
        if self.require_two_hands:
            self.message = "Pinch with both hands to stretch a string"

    def clear(self, now):
        self.strings.clear()
        self.draft = None
        self.grabs.clear()
        self.flash.clear()
        self.message = "CLEARED"
        self.message_until = now + 0.7
        return [{"type": "sustain_off_all"}]

    def undo(self, now):
        self.draft = None
        self.grabs.clear()
        if self.strings:
            self.strings.pop()
        self.message = "UNDO"
        self.message_until = now + 0.6
        return [{"type": "sustain_off_all"}]

    def update(self, hands, now):
        if self.message_until is None:
            self.message_until = now + 2.2
        elif self.message and now > self.message_until:
            self.message = ""
        self.flash = {string_id: until for string_id, until in self.flash.items() if until > now}

        parsed = _parse_hands(hands, self.pinch_threshold)
        by_id = {hand["id"]: hand for hand in parsed}
        events = []
        events.extend(self._release_lost_pinches(by_id, now))
        self._pinch_downs(parsed, now)
        if self.require_two_hands:
            self._pair_free_pinches(by_id, now)
        events.extend(self._follow_pinches(by_id, now))
        for hand in parsed:
            if hand.get("poke"):
                events.extend(self._poke_pluck(hand, now))

        for hand in parsed:
            if not hand["pinch"]:
                events.extend(self._maybe_pluck(hand, now))
            self.prev_index[hand["id"]] = hand["index"]
            self.prev_seen[hand["id"]] = now

        alive = set(by_id)
        for hand_id in list(self.prev_index):
            if hand_id not in alive:
                self.prev_index.pop(hand_id, None)
                self.prev_seen.pop(hand_id, None)
                self.pinching.pop(hand_id, None)
        return events

    def view(self):
        held = {index for index, _end in self.grabs.values()}
        drawn = []
        for index, string in enumerate(self.strings):
            drawn.append(self._draw_item(string, held=index in held, draft=False))
        if self.draft and _length(self.draft["a"], self.draft["b"]) > 8:
            drawn.append(self._draw_item(self.draft, held=True, draft=True))
        return {
            "instrument": "air",
            "title": "AIR STRINGS",
            "strings": [],
            "air_strings": drawn,
            "mode": "air",
            "message": self.message,
            "score": 0,
            "combo": 0,
            "notes_played": self.notes_played,
            "string_count": len(self.strings),
            "song": "",
            "step": 0,
            "song_len": 0,
            "target_name": "",
        }

    def _draw_item(self, string, held, draft):
        freq, name, color = tone_for_length(_length(string["a"], string["b"]))
        return {
            "ax": string["a"][0],
            "ay": string["a"][1],
            "bx": string["b"][0],
            "by": string["b"][1],
            "name": name,
            "freq": freq,
            "color": color,
            "lit": held or string.get("id") in self.flash,
            "draft": draft,
        }

    def _release_lost_pinches(self, by_id, now):
        events = []
        for hand_id in list(self.grabs):
            hand = by_id.get(hand_id)
            if hand is None or not hand["pinch"]:
                index, _end = self.grabs.pop(hand_id)
                if index < len(self.strings):
                    events.append({"type": "sustain_off", "key": f"string-{self.strings[index]['id']}"})
        for hand_id in list(self.free_pinch):
            hand = by_id.get(hand_id)
            if hand is None or not hand["pinch"]:
                self.free_pinch.pop(hand_id)
        if self.draft:
            for end in ("a", "b"):
                hand_id = self.draft.get(f"hand_{end}")
                hand = by_id.get(hand_id) if hand_id else None
                if hand_id and (hand is None or not hand["pinch"]):
                    self.draft[f"hand_{end}"] = None
            if self.require_two_hands:
                # Letting go with either hand finishes the string.
                if not self.draft.get("hand_a") or not self.draft.get("hand_b"):
                    events.extend(self._commit_or_drop(now))
            elif not self.draft.get("hand_a") and not self.draft.get("hand_b"):
                events.extend(self._commit_or_drop(now))
        return events

    def _pair_free_pinches(self, by_id, now):
        waiting = [hid for hid in self.free_pinch if hid in by_id and by_id[hid]["pinch"]]
        if self.draft is None and len(waiting) >= 2:
            if len(self.strings) >= self.max_strings:
                self.message = "STRINGS FULL"
                self.message_until = now + 1.0
                return
            a, b = sorted(waiting, key=lambda hid: self.free_pinch[hid][0])[:2]
            pa, pb = by_id[a]["pos"], by_id[b]["pos"]
            self.draft = {
                "id": self._next_id,
                "hand_a": a,
                "hand_b": b,
                "a": (float(pa[0]), float(pa[1])),
                "b": (float(pb[0]), float(pb[1])),
            }
            self.free_pinch.pop(a)
            self.free_pinch.pop(b)
        elif self.draft is None and len(waiting) == 1:
            since = self.free_pinch[waiting[0]][0]
            hint = "Pinch with BOTH hands to make a string"
            if now - since > 0.6 and self.message != hint:
                self.message = hint
                self.message_until = now + 1.6

    def _poke_pluck(self, hand, now):
        """Air press: push a fingertip toward the camera next to a string to pluck it."""
        events = []
        point = hand["index"]
        best = None
        for string in self.strings:
            d = _dist_to_segment(point, string["a"], string["b"])
            if d <= self.grab_radius and (best is None or d < best[0]):
                best = (d, string)
        if best is None:
            return events
        string = best[1]
        if now < self.ready_at.get((hand["id"], string["id"]), 0):
            return events
        self.ready_at[(hand["id"], string["id"])] = now + self.cooldown_s
        self.flash[string["id"]] = now + 0.28
        self.notes_played += 1
        freq, name, color = tone_for_length(_length(string["a"], string["b"]))
        events.append({"type": "pluck", "pos": (int(point[0]), int(point[1])), "name": name, "freq": freq,
                       "velocity": 0.85, "correct": True, "color": color, "hand": hand["id"]})
        return events

    def _pinch_downs(self, parsed, now):
        for hand in parsed:
            was_pinching = self.pinching.get(hand["id"], False)
            self.pinching[hand["id"]] = hand["pinch"]
            if hand["pinch"] and not was_pinching:
                self._pinch_down(hand["id"], hand["pos"], now)

    def _pinch_down(self, hand_id, pos, now):
        nearest = self._nearest_end(pos)
        if nearest is not None:
            distance, index, end = nearest
            if distance <= self.grab_radius and not self._end_taken(index, end):
                self.grabs[hand_id] = (index, end)
                return
        if self.require_two_hands:
            self.free_pinch[hand_id] = (now, pos)
            return
        if self.draft and self.draft.get("hand_b") is None and self.draft.get("hand_a") not in (None, hand_id):
            self.draft["hand_b"] = hand_id
            self.draft["b"] = (float(pos[0]), float(pos[1]))
            return
        if self.draft:
            return
        if len(self.strings) >= self.max_strings:
            self.message = "STRINGS FULL"
            self.message_until = now + 1.0
            return
        point = (float(pos[0]), float(pos[1]))
        self.draft = {
            "id": self._next_id,
            "hand_a": hand_id,
            "hand_b": None,
            "a": point,
            "b": point,
        }

    def _follow_pinches(self, by_id, now=0.0):
        events = []
        seen_keys = set()
        for hand_id in list(self.grabs):
            if hand_id not in self.grabs:
                continue
            index, end = self.grabs[hand_id]
            hand = by_id.get(hand_id)
            if hand is None or index >= len(self.strings):
                continue
            self.strings[index][end] = (float(hand["pos"][0]), float(hand["pos"][1]))
            if _length(self.strings[index]["a"], self.strings[index]["b"]) < self.snap_length:
                events.extend(self._snap(index, now))
                continue
            freq, _name, _color = tone_for_length(_length(self.strings[index]["a"], self.strings[index]["b"]))
            key = f"string-{self.strings[index]['id']}"
            if key not in seen_keys:
                events.append({"type": "sustain", "key": key, "freq": freq})
                seen_keys.add(key)
        if self.draft:
            for end in ("a", "b"):
                hand_id = self.draft.get(f"hand_{end}")
                hand = by_id.get(hand_id) if hand_id else None
                if hand is not None:
                    self.draft[end] = (float(hand["pos"][0]), float(hand["pos"][1]))
            length = _length(self.draft["a"], self.draft["b"])
            if length >= self.min_length:
                freq, _name, _color = tone_for_length(length)
                events.append({"type": "sustain", "key": "draft", "freq": freq})
            else:
                events.append({"type": "sustain_off", "key": "draft"})
        return events

    def _snap(self, index, now):
        """Ends pushed together: the string disappears."""
        string = self.strings.pop(index)
        mid = (int((string["a"][0] + string["b"][0]) / 2), int((string["a"][1] + string["b"][1]) / 2))
        new_grabs = {}
        for hid, (i, end) in self.grabs.items():
            if i == index:
                continue
            new_grabs[hid] = (i - 1 if i > index else i, end)
        self.grabs = new_grabs
        self.message = "SNAP!"
        self.message_until = now + 0.6
        return [{"type": "sustain_off", "key": f"string-{string['id']}"},
                {"type": "snap", "pos": mid, "color": string["color"], "size": 40, "name": ""}]

    def _commit_or_drop(self, now):
        draft = self.draft
        self.draft = None
        events = [{"type": "sustain_off", "key": "draft"}]
        if draft is None or _length(draft["a"], draft["b"]) < self.min_length:
            return events
        freq, name, color = tone_for_length(_length(draft["a"], draft["b"]))
        self.strings.append(
            {
                "id": draft["id"],
                "a": draft["a"],
                "b": draft["b"],
                "freq": freq,
                "name": name,
                "color": color,
            }
        )
        self._next_id += 1
        self.message = name
        self.message_until = now + 0.7
        return events

    def _maybe_pluck(self, hand, now):
        previous = self.prev_index.get(hand["id"])
        gap = now - self.prev_seen.get(hand["id"], now)
        if previous is None or gap > 0.25:
            return []
        current = hand["index"]
        speed = math.hypot(current[0] - previous[0], current[1] - previous[1])
        if speed < 6:
            return []
        events = []
        for index, string in enumerate(self.strings):
            if self._hand_holds(hand["id"], index):
                continue
            was_far = _dist_to_segment(previous, string["a"], string["b"]) > 18
            is_close = _dist_to_segment(current, string["a"], string["b"]) <= 18
            crossed = _segments_cross(previous, current, string["a"], string["b"])
            if not crossed and not (was_far and is_close):
                continue
            if now < self.ready_at.get((hand["id"], string["id"]), 0):
                continue
            self.ready_at[(hand["id"], string["id"])] = now + self.cooldown_s
            self.flash[string["id"]] = now + 0.28
            self.notes_played += 1
            freq, name, color = tone_for_length(_length(string["a"], string["b"]))
            events.append(
                {
                    "type": "pluck",
                    "pos": (int((string["a"][0] + string["b"][0]) / 2), int((string["a"][1] + string["b"][1]) / 2)),
                    "name": name,
                    "freq": freq,
                    "velocity": min(1.0, 0.4 + speed / 220.0),
                    "correct": True,
                    "color": color,
                    "hand": hand["id"],
                }
            )
        return events

    def _nearest_end(self, pos):
        best = None
        for index, string in enumerate(self.strings):
            for end in ("a", "b"):
                distance = math.hypot(pos[0] - string[end][0], pos[1] - string[end][1])
                if best is None or distance < best[0]:
                    best = (distance, index, end)
        return best

    def _end_taken(self, index, end):
        return any(grab == (index, end) for grab in self.grabs.values())

    def _hand_holds(self, hand_id, index):
        grab = self.grabs.get(hand_id)
        return grab is not None and grab[0] == index


def _parse_hands(hands, pinch_threshold):
    parsed = []
    for hand, hand_id in zip(hands, hand_ids(hands)):
        landmarks = hand.get("landmarks") or []
        if len(landmarks) < 21:
            continue
        thumb = landmarks[4]
        index = landmarks[8]
        parsed.append(
            {
                "id": hand_id,
                "pinch": pinch_of(hand, pinch_threshold),
                "pos": ((thumb[0] + index[0]) / 2.0, (thumb[1] + index[1]) / 2.0),
                "index": (float(index[0]), float(index[1])),
                "poke": bool(hand.get("poke")),
            }
        )
    return parsed
