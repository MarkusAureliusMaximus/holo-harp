import unittest

import numpy as np

from src.harp import Harp
from src.hologram_renderer import HologramRenderer


class RendererTests(unittest.TestCase):
    def test_harp_strings_light_the_frame(self):
        harp = Harp()
        harp.layout(1280, 720)
        harp.flash[0] = 10_000
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        renderer = HologramRenderer()
        output = renderer.render(frame, harp.view(), hands=[])
        self.assertEqual(output.shape, frame.shape)
        column = output[:, harp.xs[0]]
        self.assertGreater(int(column.max()), 100)

    def test_air_strings_do_not_draw_the_piano(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        renderer = HologramRenderer()
        view = {
            "instrument": "air",
            "title": "AIR STRINGS",
            "strings": [
                {
                    "x": 10,
                    "y0": 40,
                    "y1": 500,
                    "name": "C4",
                    "color": (255, 255, 255),
                    "lit": True,
                    "targeted": True,
                }
            ],
            "air_strings": [
                {
                    "ax": 300,
                    "ay": 80,
                    "bx": 300,
                    "by": 520,
                    "name": "A3",
                    "color": (255, 255, 255),
                    "lit": True,
                    "draft": False,
                }
            ],
            "message": "",
            "string_count": 1,
            "notes_played": 0,
        }
        output = renderer.render(frame, view, hands=[])
        self.assertLess(int(output[:, 10].max()), 40)
        self.assertGreater(int(output[:, 300].max()), 100)

    def test_pluck_adds_a_ripple(self):
        renderer = HologramRenderer()
        renderer.update(
            [
                {
                    "type": "pluck",
                    "pos": (400, 300),
                    "name": "E4",
                    "color": (255, 255, 0),
                    "correct": True,
                }
            ]
        )
        self.assertEqual(len(renderer.ripples), 1)
        self.assertTrue(renderer.particles)


if __name__ == "__main__":
    unittest.main()
