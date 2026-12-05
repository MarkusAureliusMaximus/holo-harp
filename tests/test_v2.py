"""Tests for the v2 robustness features and new games. No camera or sound card needed."""

import json
import math
import os
import tempfile
import unittest

import numpy as np

from src.audio_synth import Synth
from src.bubbles import BubbleGame
from src.filters import OneEuroFilter
from src.hand_tracker import HandPipeline, LightingAdjuster
from src.harp import Harp
from src.main import App
from src.menu import DwellMenu
from src.paint import MagicPaint
from src.progress import Progress


def norm_hand(cx, cy, size=0.12, pinch=False):
    """21 normalised landmarks shaped roughly like an upright open hand."""
    pts = [(cx, cy + size, 0.0)] * 21
    pts[0] = (cx, cy + size, 0.0)
    pts[9] = (cx, cy + size * 0.1, 0.0)
    pts[8] = (cx - size * 0.3, cy - size * 0.6, 0.0)
    pts[4] = (pts[8][0] + 0.004, pts[8][1] + 0.004, 0.0) if pinch else (cx - size * 0.9, cy, 0.0)
    return pts


def px_hand(x, y, hid="hand-1", pinch=False, pose="point", scale=90):
    lm = [(x, y + int(scale * 1.9), 0.0)] * 21
    lm[0] = (x, y + int(scale * 1.9), 0.0)
    lm[9] = (x, y + int(scale * 0.9), 0.0)
    lm[6] = (x - 10, y + int(scale * 0.5), 0.0)
    lm[8] = (x, y, 0.0)
    for tip, pip, dx in ((12, 10, 15), (16, 14, 30), (20, 18, 45)):
        if pose == "point":
            lm[pip] = (x + dx, y + int(scale * 0.6), 0.0)
            lm[tip] = (x + dx, y + int(scale * 0.95), 0.0)
        else:
            lm[pip] = (x + dx, y + int(scale * 0.5), 0.0)
            lm[tip] = (x + dx, y - 10, 0.0)
    lm[4] = (x + 8, y + 5, 0.0) if pinch else (x - 80, y + 60, 0.0)
    return {"id": hid, "label": "Right", "landmarks": lm, "pinch": pinch, "predicted": False}


class FilterTests(unittest.TestCase):
    def test_one_euro_reduces_jitter(self):
        rng = np.random.default_rng(1)
        f = OneEuroFilter(min_cutoff=1.4, beta=0.015)
        raw, smooth = [], []
        for i in range(120):
            value = np.array([500.0 + rng.normal(0, 4.0)])
            raw.append(value[0])
            smooth.append(f(value, i / 30.0)[0])
        self.assertLess(np.std(smooth[20:]), np.std(raw[20:]) * 0.6)

    def test_one_euro_follows_fast_moves(self):
        f = OneEuroFilter(min_cutoff=1.4, beta=0.015)
        out = None
        for i in range(30):
            out = f(np.array([i * 40.0]), i / 30.0)
        self.assertGreater(out[0], 29 * 40.0 - 120)


class PipelineTests(unittest.TestCase):
    def test_ids_survive_handedness_flips(self):
        pipe = HandPipeline({"tracking": {"smoothing": False}})
        first = pipe.update([("Left", norm_hand(0.3, 0.5)), ("Right", norm_hand(0.7, 0.5))], 1280, 720, 0.0)
        ids = {round(h["landmarks"][0][0] / 100): h["id"] for h in first}
        # MediaPipe swaps both labels for one frame. Ids must stay with position.
        second = pipe.update([("Right", norm_hand(0.31, 0.5)), ("Left", norm_hand(0.69, 0.5))], 1280, 720, 0.033)
        ids2 = {round(h["landmarks"][0][0] / 100): h["id"] for h in second}
        self.assertEqual(ids, ids2)

    def test_dropout_grace_holds_the_hand(self):
        pipe = HandPipeline({"tracking": {"dropout_grace": 0.15}})
        pipe.update([("Right", norm_hand(0.5, 0.5))], 1280, 720, 0.0)
        held = pipe.update([], 1280, 720, 0.1)
        self.assertEqual(len(held), 1)
        self.assertTrue(held[0]["predicted"])
        gone = pipe.update([], 1280, 720, 0.3)
        self.assertEqual(gone, [])

    def test_pinch_works_near_and_far(self):
        for size in (0.06, 0.25):
            pipe = HandPipeline({"tracking": {"smoothing": False}})
            open_hand = pipe.update([("Right", norm_hand(0.5, 0.5, size))], 1280, 720, 0.0)[0]
            self.assertFalse(open_hand["pinch"], size)
            pipe.update([("Right", norm_hand(0.5, 0.5, size, pinch=True))], 1280, 720, 0.03)
            pinched = pipe.update([("Right", norm_hand(0.5, 0.5, size, pinch=True))], 1280, 720, 0.06)[0]
            self.assertTrue(pinched["pinch"], size)

    def test_smoothing_steadies_a_shaky_hand(self):
        rng = np.random.default_rng(3)
        pipe = HandPipeline()
        xs = []
        for i in range(60):
            jitter = rng.normal(0, 0.004)
            hand = pipe.update([("Right", norm_hand(0.5 + jitter, 0.5))], 1280, 720, i / 30.0)[0]
            xs.append(hand["landmarks"][8][0])
        self.assertLess(np.std(xs[10:]), 0.004 * 1280 * 0.6)


class LightingTests(unittest.TestCase):
    def test_dark_frame_is_brightened_for_the_model(self):
        light = LightingAdjuster()
        dark = np.full((360, 640, 3), 30, np.uint8)
        dark[100:200, 200:300] = 60
        for _ in range(30):
            display, infer, info = light.apply(dark)
        self.assertTrue(info["boosted"])
        self.assertGreater(infer.mean(), dark.mean() * 1.8)

    def test_bright_frame_is_untouched(self):
        light = LightingAdjuster()
        ramp = np.tile(np.linspace(20, 240, 640, dtype=np.float32), (360, 1))
        frame = np.dstack([ramp, ramp, ramp]).astype(np.uint8)
        for _ in range(30):
            display, infer, info = light.apply(frame)
        self.assertFalse(info["boosted"])
        self.assertIs(infer, frame)


class HarpKidsTests(unittest.TestCase):
    def test_kids_mode_has_pentatonic_strings_and_no_miss(self):
        harp = Harp()
        harp.set_audience(True)
        self.assertEqual([n for n, _f in harp.notes], ["C4", "D4", "E4", "G4", "A4", "C5"])
        harp.layout(1280, 720)
        harp.challenge(0.0)
        wrong = harp._pluck("h", len(harp.notes) - 1, 300, 0.8, 1.0)
        self.assertTrue(wrong["correct"])
        self.assertNotEqual(harp.message, "MISS")


class BubbleTests(unittest.TestCase):
    def test_touching_start_bubble_starts_round_and_pops_score(self):
        game = BubbleGame(seed=4)
        game.reset(0.0)
        game.update([], 1280, 720, 1.0)
        events = game.update([px_hand(640, 360)], 1280, 720, 1.1)
        self.assertIn("start", [e["type"] for e in events])
        self.assertEqual(game.state, "playing")
        game.bubbles = [{"x": 300, "y": 300, "r": 40, "vy": 0, "wobble": 0, "kind": "note",
                         "note": ("C4", 261.63), "color": (255, 0, 0), "born": 0}]
        events = game.update([px_hand(300, 300)], 1280, 720, 1.2)
        self.assertEqual(game.popped, 1)
        self.assertGreater(game.score, 0)

    def test_bombs_cost_points_for_adults_only(self):
        game = BubbleGame(seed=1)
        game.start(0.0)
        game.score = 500
        game.ready_at = 0
        game.bubbles = [{"x": 300, "y": 300, "r": 40, "vy": 0, "wobble": 0, "kind": "bomb",
                         "note": ("C4", 261.63), "color": (0, 0, 255), "born": 0}]
        game.update([px_hand(300, 300)], 1280, 720, 0.5)
        self.assertEqual(game.score, 350)
        kids = BubbleGame(seed=1)
        kids.set_audience(True)
        kids.start(0.0)
        for i in range(400):
            kids.update([], 1280, 720, i * 0.05)
            self.assertFalse(any(b["kind"] == "bomb" for b in kids.bubbles))

    def test_round_ends(self):
        game = BubbleGame({"bubbles": {"round_seconds": 2}})
        game.start(0.0)
        events = []
        for i in range(80):
            events += game.update([], 1280, 720, i * 0.05)
        self.assertIn("round_over", [e["type"] for e in events])
        self.assertEqual(game.state, "over")


class PaintTests(unittest.TestCase):
    def test_pointing_paints_and_trails_fade(self):
        paint = MagicPaint({"paint": {"fade_seconds": 1.0}})
        for i in range(20):
            paint.update([px_hand(200 + i * 10, 300)], 1280, 720, i * 0.03)
        self.assertGreater(sum(len(s["points"]) for s in paint.strokes), 10)
        paint.update([], 1280, 720, 5.0)
        self.assertEqual(paint.strokes, [])

    def test_open_hand_does_not_paint(self):
        paint = MagicPaint()
        for i in range(20):
            paint.update([px_hand(200 + i * 10, 300, pose="open")], 1280, 720, i * 0.03)
        self.assertEqual(paint.points_drawn, 0)

    def test_two_open_palms_wipe(self):
        paint = MagicPaint()
        for i in range(10):
            paint.update([px_hand(200 + i * 10, 300)], 1280, 720, i * 0.03)
        events = []
        for i in range(50):
            events += paint.update([px_hand(300, 300, "a", pose="open"), px_hand(900, 300, "b", pose="open")],
                                   1280, 720, 1.0 + i * 0.03)
        self.assertIn("whoosh", [e["type"] for e in events])


class MenuTests(unittest.TestCase):
    def test_dwell_selects_and_passing_by_does_not(self):
        menu = DwellMenu(dwell_s=1.0)
        menu.arm(0.0, delay=0.0)
        x0, y0, x1, y1 = menu.buttons[0].pixel_rect(1280, 720)
        hand = px_hand((x0 + x1) // 2, (y0 + y1) // 2)
        chosen = None
        for i in range(10):
            chosen = chosen or menu.update([hand], 1280, 720, i * 0.03)
        self.assertIsNone(chosen)
        for i in range(10, 50):
            chosen = chosen or menu.update([hand], 1280, 720, i * 0.03)
        self.assertEqual(chosen, "harp")


class ProgressTests(unittest.TestCase):
    def test_badges_unlock_once_and_persist(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.json")
            prog = Progress(path)
            first = prog.note_played()
            self.assertEqual([b["id"] for b in first], ["first_note"])
            self.assertEqual(prog.note_played(), [])
            _out, new_high = prog.bubble_round("bubbles", 900, 30)
            self.assertTrue(new_high)
            prog.save()
            again = Progress(path)
            self.assertTrue(again.has("first_note"))
            self.assertTrue(again.has("bubbles_25"))
            self.assertEqual(again.high_score("bubbles"), 900)
            with open(path, encoding="utf-8") as handle:
                self.assertIn("badges", json.load(handle))

    def test_corrupt_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("{not json")
            self.assertEqual(Progress(path).data["badges"], [])


class SynthTests(unittest.TestCase):
    def _synth(self):
        synth = Synth(enabled=False)
        synth.ready = True  # mix without a sound card
        return synth

    def test_every_timbre_makes_bounded_sound(self):
        from src.audio_synth import TIMBRES

        for name in TIMBRES:
            synth = self._synth()
            synth.play(440.0, 0.9, timbre=name)
            block = synth.render_block(2048)
            self.assertGreater(float(np.abs(block).max()), 0.001, name)
            self.assertLessEqual(float(np.abs(block).max()), 1.0, name)

    def test_delayed_note_waits(self):
        synth = self._synth()
        synth.play(440.0, 0.9, delay=0.5)
        self.assertEqual(float(np.abs(synth.render_block(1024)).max()), 0.0)

    def test_many_notes_do_not_clip(self):
        synth = self._synth()
        synth.set_volume(0.8)
        for i in range(60):
            synth.play(200 + i * 20, 1.0)
        block = synth.render_block(1024)
        self.assertLessEqual(float(np.abs(block).max()), 1.0)


class AppFlowTests(unittest.TestCase):
    def test_menu_to_game_and_home_corner_back(self):
        synth = Synth(enabled=False)
        app = App({}, synth, Progress(None))
        self.assertEqual(app.screen, "menu")
        x0, y0, x1, y1 = app.menu.buttons[2].pixel_rect(1280, 720)
        hand = px_hand((x0 + x1) // 2, (y0 + y1) // 2)
        t = 0.0
        for _ in range(90):
            t += 1 / 30
            app.step((1280, 720), [hand], t, 1 / 30)
        self.assertEqual(app.screen, "bubbles")
        (cx, cy), _r = app.home.center_radius(1280, 720)
        corner = px_hand(cx, cy)
        for _ in range(120):
            t += 1 / 30
            app.step((1280, 720), [corner], t, 1 / 30)
        self.assertEqual(app.screen, "menu")

    def test_kids_toggle_and_keys(self):
        app = App({}, Synth(enabled=False), Progress(None))
        app.key(ord("k"), 0.0)
        self.assertTrue(app.kids)
        self.assertTrue(app.harp.kids and app.bubbles.kids and app.paint.kids)
        app.key(ord("4"), 0.0)
        self.assertEqual(app.screen, "paint")
        self.assertFalse(app.key(ord("q"), 0.0))

    def test_no_hands_hint_appears(self):
        app = App({}, Synth(enabled=False), Progress(None))
        scene = app.step((1280, 720), [], 0.0)
        self.assertFalse(scene["no_hands"])
        scene = app.step((1280, 720), [], 3.0)
        self.assertTrue(scene["no_hands"])


if __name__ == "__main__":
    unittest.main()
