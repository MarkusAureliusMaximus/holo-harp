import unittest

from src.air_strings import AirStrings, tone_for_length


def hand(x, y, label="Right", pinch=False):
    landmarks = [(0, 0, 0.0)] * 21
    if pinch:
        landmarks[4] = (x, y, 0.0)
        landmarks[8] = (x, y, 0.0)
    else:
        landmarks[4] = (x - 140, y, 0.0)
        landmarks[8] = (x, y, 0.0)
    return {"label": label, "landmarks": landmarks}


class AirStringTests(unittest.TestCase):
    def test_longer_strings_are_lower_and_a_different_color(self):
        short_freq, _short_name, short_color = tone_for_length(70)
        long_freq, _long_name, long_color = tone_for_length(420)
        self.assertGreater(short_freq, long_freq)
        self.assertNotEqual(short_color, long_color)

    def test_one_hand_pinch_drag_does_not_make_a_string(self):
        air = AirStrings()
        air.update([hand(200, 180, pinch=True)], 0.1)
        air.update([hand(200, 420, pinch=True)], 0.9)
        air.update([hand(200, 420, pinch=False)], 1.0)
        self.assertEqual(air.strings, [])
        self.assertIn("BOTH", air.message)

    def test_both_hands_pinched_make_a_string_between_them(self):
        air = AirStrings()
        air.update([hand(200, 200, "Right", pinch=True)], 0.1)
        air.update([hand(200, 200, "Right", pinch=True), hand(600, 260, "Left", pinch=True)], 0.2)
        events = air.update([hand(150, 200, "Right", pinch=True), hand(650, 260, "Left", pinch=True)], 0.3)
        self.assertTrue(any(event["type"] == "sustain" for event in events))
        air.update([hand(150, 200, "Right", pinch=True), hand(650, 260, "Left", pinch=False)], 0.4)
        self.assertEqual(len(air.strings), 1)
        ends = sorted([air.strings[0]["a"][0], air.strings[0]["b"][0]])
        self.assertLess(ends[0], 200)
        self.assertGreater(ends[1], 600)

    def test_pushing_ends_together_snaps_the_string(self):
        air = AirStrings()
        self._grow(air, 100, 100, 100, 400, 0.0)
        self.assertEqual(len(air.strings), 1)
        air.update([hand(100, 400, pinch=True)], 1.0)
        events = air.update([hand(100, 110, pinch=True)], 1.1)
        self.assertEqual(air.strings, [])
        self.assertIn("snap", [event["type"] for event in events])

    def test_poke_next_to_a_string_plucks_it(self):
        air = AirStrings()
        self._grow(air, 100, 100, 100, 400, 0.0)
        poker = hand(120, 250, "Left")
        poker["poke"] = True
        events = air.update([poker], 1.0)
        self.assertEqual([event["type"] for event in events if event["type"] == "pluck"], ["pluck"])

    def test_legacy_single_hand_mode_still_available(self):
        air = AirStrings({"air": {"require_two_hands": False}})
        air.update([hand(200, 180, pinch=True)], 0.1)
        self.assertEqual(air.strings, [])
        events = air.update([hand(200, 420, pinch=True)], 0.2)
        self.assertTrue(any(event["type"] == "sustain" for event in events))
        air.update([hand(200, 420, pinch=False)], 0.4)
        self.assertEqual(len(air.strings), 1)
        self.assertGreater(air.strings[0]["freq"], 0)
        self.assertEqual(air.view()["instrument"], "air")
        self.assertEqual(air.view()["strings"], [])

    def test_a_tiny_pinch_does_not_keep_a_string(self):
        air = AirStrings()
        air.update([hand(200, 200, pinch=True)], 0.1)
        air.update([hand(210, 206, pinch=True)], 0.2)
        air.update([hand(210, 206, pinch=False)], 0.4)
        self.assertEqual(air.strings, [])

    def test_two_hands_grow_one_string(self):
        air = AirStrings()
        air.update(
            [hand(180, 200, "Right", pinch=True), hand(180, 200, "Left", pinch=True)],
            0.1,
        )
        air.update(
            [hand(180, 200, "Right", pinch=True), hand(560, 200, "Left", pinch=True)],
            0.25,
        )
        air.update(
            [hand(180, 200, "Right", pinch=False), hand(560, 200, "Left", pinch=False)],
            0.5,
        )
        self.assertEqual(len(air.strings), 1)
        ends = (air.strings[0]["a"][0], air.strings[0]["b"][0])
        self.assertLess(min(ends), 200)
        self.assertGreater(max(ends), 500)

    def test_pinching_an_end_stretches_the_pitch(self):
        air = AirStrings()
        self._grow(air, 100, 100, 100, 280, 0.0)
        before = air.strings[0]["freq"]
        air.update([hand(100, 280, pinch=True)], 0.8)
        events = air.update([hand(100, 520, pinch=True)], 1.0)
        after = tone_for_length(abs(air.strings[0]["a"][1] - air.strings[0]["b"][1]))[0]
        self.assertLess(after, before)
        self.assertTrue(any(event["type"] == "sustain" and event["freq"] == after for event in events))

    def test_the_other_hand_plucks(self):
        air = AirStrings()
        self._grow(air, 120, 200, 460, 200, 0.0)
        air.update([hand(280, 80, "Left", pinch=False)], 0.6)
        events = air.update([hand(280, 360, "Left", pinch=False)], 0.75)
        plucks = [event for event in events if event["type"] == "pluck"]
        self.assertEqual(len(plucks), 1)
        self.assertEqual(plucks[0]["freq"], air.strings[0]["freq"])

    def test_a_second_pinch_creates_another_string(self):
        air = AirStrings()
        self._grow(air, 100, 80, 100, 260, 0.0)
        self._grow(air, 400, 80, 400, 300, 1.0)
        self.assertEqual(len(air.strings), 2)
        self.assertNotEqual(air.strings[0]["color"], air.strings[1]["color"])

    def _grow(self, air, x1, y1, x2, y2, start):
        """Both hands pinch, one at each end, then let go."""
        air.update([hand(x1, y1, "Right", pinch=True), hand(x2, y2, "Left", pinch=True)], start + 0.1)
        air.update([hand(x1, y1, "Right", pinch=True), hand(x2, y2, "Left", pinch=True)], start + 0.2)
        air.update([hand(x1, y1, "Right", pinch=False), hand(x2, y2, "Left", pinch=False)], start + 0.4)


if __name__ == "__main__":
    unittest.main()
