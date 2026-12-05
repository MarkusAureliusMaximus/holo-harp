import unittest

from src.harp import Harp, resolve_notes


def hand_at(x, y, label="Right", pinch=False):
    landmarks = [(0, 0, 0.0)] * 21
    if pinch:
        landmarks[4] = (x + 8, y, 0.0)
    else:
        landmarks[4] = (x - 80, y, 0.0)
    landmarks[8] = (x, y, 0.0)
    return {"label": label, "landmarks": landmarks}


class HarpTests(unittest.TestCase):
    def test_unknown_note_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_notes(["C4", "H7"])

    def test_sweep_plays_crossed_strings_in_order(self):
        harp = Harp()
        harp.update([], 1280, 720, 0.0)
        harp.update([hand_at(80, 300)], 1280, 720, 0.05)
        events = harp.update([hand_at(1200, 320)], 1280, 720, 0.12)
        names = [event["name"] for event in events]
        order = [name for name, _freq in harp.notes]
        self.assertGreaterEqual(len(names), 6)
        self.assertEqual(names, sorted(names, key=order.index))
        self.assertEqual(harp.notes_played, len(names))
        self.assertEqual(harp.score, 0)

    def test_tracking_gap_does_not_strum(self):
        harp = Harp()
        harp.update([hand_at(80, 300)], 1280, 720, 0.1)
        events = harp.update([hand_at(1200, 300)], 1280, 720, 2.0)
        self.assertEqual(events, [])

    def test_cooldown_blocks_a_quick_return(self):
        harp = Harp()
        harp.update([hand_at(80, 300)], 1280, 720, 0.1)
        first = harp.update([hand_at(1200, 300)], 1280, 720, 0.2)
        self.assertTrue(first)
        second = harp.update([hand_at(80, 300)], 1280, 720, 0.25)
        self.assertEqual(second, [])

    def test_pinch_plucks_the_nearest_string(self):
        harp = Harp()
        harp.update([], 1280, 720, 0.0)
        x = harp.xs[0]
        events = harp.update([hand_at(x, 300, pinch=True)], 1280, 720, 0.2)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["name"], "C4")
        self.assertAlmostEqual(events[0]["freq"], 261.63)

    def test_challenge_scores_only_the_target(self):
        harp = Harp()
        harp.challenge(0.0)
        harp.update([], 1280, 720, 0.0)
        target = harp.songs[0][1][0]
        index = next(i for i, (name, _freq) in enumerate(harp.notes) if name == target)
        x = harp.xs[index]
        harp.update([hand_at(x - 30, 280)], 1280, 720, 0.2)
        events = harp.update([hand_at(x + 30, 280)], 1280, 720, 0.3)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["correct"])
        self.assertEqual(harp.score, 100)
        self.assertEqual(harp.combo, 1)
        self.assertEqual(harp.step, 1)

        wrong = harp.xs[(index + 1) % len(harp.xs)]
        harp.update([hand_at(wrong - 30, 280)], 1280, 720, 1.0)
        missed = harp.update([hand_at(wrong + 30, 280)], 1280, 720, 1.1)
        self.assertEqual(len(missed), 1)
        self.assertFalse(missed[0]["correct"])
        self.assertEqual(harp.step, 1)
        self.assertEqual(harp.combo, 0)
        self.assertEqual(harp.score, 100)

    def test_challenge_song_clears_and_advances(self):
        harp = Harp()
        harp.mode = "challenge"
        harp.song_i = 0
        harp.step = len(harp.songs[0][1]) - 1
        harp.update([], 1280, 720, 0.0)
        x = harp.xs[0]  # Twinkle ends on C4, the first string.
        harp.update([hand_at(x - 30, 300)], 1280, 720, 0.2)
        events = harp.update([hand_at(x + 30, 300)], 1280, 720, 0.3)
        self.assertTrue(events[0]["correct"])
        self.assertEqual(harp.song_i, 1)
        self.assertEqual(harp.step, 0)
        self.assertIn("CLEAR", harp.message)

    def test_two_hands_are_separate_controllers(self):
        harp = Harp()
        harp.update([], 1280, 720, 0.0)
        left_x = harp.xs[0]
        right_x = harp.xs[-1]
        harp.update(
            [hand_at(left_x - 20, 200, "Left"), hand_at(right_x - 20, 500, "Right")],
            1280,
            720,
            0.2,
        )
        events = harp.update(
            [hand_at(left_x + 20, 200, "Left"), hand_at(right_x + 20, 500, "Right")],
            1280,
            720,
            0.3,
        )
        hands = {event["hand"] for event in events}
        self.assertIn("Left", hands)
        self.assertIn("Right", hands)


if __name__ == "__main__":
    unittest.main()
