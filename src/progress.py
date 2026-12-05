"""High scores and badges, saved to a small JSON file on this computer."""

import json
import os

ACHIEVEMENTS = {
    "first_note": ("First Note!", "Play your very first note"),
    "notes_100": ("Music Maker", "Play 100 notes"),
    "notes_1000": ("Maestro", "Play 1,000 notes"),
    "combo_10": ("On Fire", "Get a 10 combo on the harp"),
    "song_clear": ("Rock Star", "Finish a song"),
    "songbook": ("Songbook", "Finish 3 different songs"),
    "string_maker": ("String Theory", "Make 5 air strings"),
    "bubbles_25": ("Bubble Buster", "Pop 25 bubbles in one round"),
    "bubble_combo_15": ("Bubble Streak", "Pop 15 bubbles in a row"),
    "gold": ("Golden Touch", "Pop a golden bubble"),
    "painter": ("Light Painter", "Paint 500 sparkles"),
    "wipe": ("Clean Sky", "Wipe the sky with two open hands"),
    "two_hands": ("Two Hands", "Show the camera both hands"),
    "depth_20": ("Deep Diver", "Pop 20 depth bubbles in one round"),
    "orbs_25": ("Hologram Hero", "Touch 25 orbs in the Hologram Lab"),
}


class Progress:
    def __init__(self, path=None):
        self.path = path
        self.data = {"stats": {}, "badges": [], "high": {}, "songs": []}
        self._dirty = False
        if path and os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    for key in self.data:
                        if key in loaded:
                            self.data[key] = loaded[key]
            except (OSError, ValueError):
                pass

    # --- helpers -----------------------------------------------------------
    def _bump(self, key, amount=1):
        stats = self.data["stats"]
        stats[key] = stats.get(key, 0) + amount
        self._dirty = True
        return stats[key]

    def _unlock(self, badge_id, out):
        if badge_id in ACHIEVEMENTS and badge_id not in self.data["badges"]:
            self.data["badges"].append(badge_id)
            self._dirty = True
            title, desc = ACHIEVEMENTS[badge_id]
            out.append({"id": badge_id, "title": title, "desc": desc})

    def has(self, badge_id):
        return badge_id in self.data["badges"]

    def high_score(self, game):
        return int(self.data["high"].get(game, 0))

    # --- events ------------------------------------------------------------
    def note_played(self, count=1):
        out = []
        total = self._bump("notes", count)
        self._unlock("first_note", out)
        if total >= 100:
            self._unlock("notes_100", out)
        if total >= 1000:
            self._unlock("notes_1000", out)
        return out

    def harp_combo(self, combo):
        out = []
        if combo >= 10:
            self._unlock("combo_10", out)
        return out

    def song_cleared(self, title):
        out = []
        self._unlock("song_clear", out)
        if title not in self.data["songs"]:
            self.data["songs"].append(title)
            self._dirty = True
        if len(self.data["songs"]) >= 3:
            self._unlock("songbook", out)
        return out

    def strings_made(self, count):
        out = []
        if count >= 5:
            self._unlock("string_maker", out)
        return out

    def bubble_popped(self, combo, gold):
        out = []
        if combo >= 15:
            self._unlock("bubble_combo_15", out)
        if gold:
            self._unlock("gold", out)
        return out

    def bubble_round(self, game_key, score, popped):
        out = []
        if popped >= 25:
            self._unlock("bubbles_25", out)
        new_high = score > self.high_score(game_key)
        if new_high:
            self.data["high"][game_key] = int(score)
            self._dirty = True
        return out, new_high

    def depth_popped(self, popped):
        out = []
        if popped >= 20:
            self._unlock("depth_20", out)
        return out

    def orb_touched(self, total):
        out = []
        if total >= 25:
            self._unlock("orbs_25", out)
        return out

    def painted(self, total):
        out = []
        if total >= 500:
            self._unlock("painter", out)
        return out

    def wiped(self):
        out = []
        self._unlock("wipe", out)
        return out

    def hands_seen(self, count):
        out = []
        if count >= 2:
            self._unlock("two_hands", out)
        return out

    def save(self, force=False):
        if not self.path or not (self._dirty or force):
            return
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.data, handle, indent=2)
        os.replace(tmp, self.path)
        self._dirty = False
