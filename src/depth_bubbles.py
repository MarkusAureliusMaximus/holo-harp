"""Depth Bubbles. Bubbles float at three depths: NEAR, MIDDLE and FAR.

Reach toward the camera for orange (near) bubbles, hold your hand back for
blue (far) ones. A bubble only pops when your finger is at its depth. The
gauge on the right shows where your fingertip is. Works best with two
calibrated cameras; with one camera, depth comes from the size of your hand.
Kids get two depths and a wide margin.
"""

import math

from src.bubbles import BubbleGame
from src.depth import DepthRange

LAYER_COLORS = {
    3: [(60, 150, 255), (110, 255, 120), (255, 150, 70)],  # near orange, mid green, far blue (BGR)
    2: [(60, 150, 255), (255, 150, 70)],
}
LAYER_NAMES = {3: ["NEAR", "MIDDLE", "FAR"], 2: ["NEAR", "FAR"]}
LAYER_SIZE = {3: [1.25, 1.0, 0.78], 2: [1.2, 0.85]}


class DepthBubbleGame(BubbleGame):
    def __init__(self, config=None, seed=None):
        super().__init__(config, seed)
        dcfg = (config or {}).get("depth", {})
        self.range = DepthRange(float(dcfg.get("near_mm", 350)), float(dcfg.get("far_mm", 750)),
                                auto=bool(dcfg.get("range_auto", True)))
        self.tolerance = float(dcfg.get("layer_tolerance", 0.35))
        self.finger_depths = []
        self.hint_until = 0.0
        self.depth_source = None

    @property
    def layers(self):
        return 2 if self.kids else 3

    def _spawn(self, now):
        super()._spawn(now)
        b = self.bubbles[-1]
        if b["kind"] == "bomb" and self.rng.random() < 0.5:
            b["kind"] = "note"
        layer = self.rng.randrange(self.layers)
        b["layer"] = layer
        b["r"] *= LAYER_SIZE[self.layers][layer]
        if b["kind"] == "note":
            b["color"] = LAYER_COLORS[self.layers][layer]

    def update(self, hands, width, height, now):
        self.finger_depths = []
        for hand in hands:
            depth = hand.get("depth")
            if depth is None or hand.get("predicted"):
                continue
            self.range.add(depth)
            self.depth_source = hand.get("depth_source")
            layer, pos = self.range.layer(depth, self.layers)
            lm = hand["landmarks"]
            self.finger_depths.append({"pos": pos, "layer": layer, "x": lm[8][0], "y": lm[8][1]})
        return super().update(hands, width, height, now)

    def _hit(self, b, tips, now, events):
        for tx, ty, hand in tips:
            if math.hypot(tx - b["x"], ty - b["y"]) > b["r"] * 1.05:
                continue
            if b["kind"] == "start" or "layer" not in b or hand.get("depth") is None:
                return True
            _layer, pos = self.range.layer(hand["depth"], self.layers)
            band = 1.0 / self.layers
            centre = (b["layer"] + 0.5) * band
            tol = self.tolerance * (2.2 if self.kids else 1.0)
            if abs(pos - centre) <= band * (0.5 + tol):
                return True
            if now > self.hint_until:
                self.hint_until = now + 0.8
                word = "CLOSER!" if pos > centre else "FARTHER!"
                events.append({"type": "hint", "pos": (int(b["x"]), int(b["y"] - b["r"])), "name": word})
        return False

    def view(self, now=None):
        scene = super().view(now)
        near, far = self.range.range()
        scene.update({
            "instrument": "depth",
            "title": "DEPTH BUBBLES",
            "layers": self.layers,
            "layer_names": LAYER_NAMES[self.layers],
            "layer_colors": LAYER_COLORS[self.layers],
            "finger_depths": list(self.finger_depths),
            "depth_range": (round(near), round(far)),
            "depth_source": self.depth_source,
        })
        return scene
