"""Tiny 3D renderer on top of OpenCV: orbit camera, glowing hand skeletons,
floor grid with hand shadows, orbs, and red/cyan anaglyph 3D.

Coordinates are millimetres in the primary camera frame (x right, y down,
z away). With yaw = pitch = 0 the virtual camera sits where the real one is.
"""

import math

import cv2
import numpy as np

from src.hand_tracker import HAND_CONNECTIONS

TIPS = (4, 8, 12, 16, 20)


def _rot(yaw, pitch):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return rx @ ry


class OrbitCamera:
    VIEWS = ("orbit", "front", "side", "top")

    def __init__(self):
        self.view = "orbit"
        self.target = np.array([0.0, 0.0, 550.0])
        self.yaw = 0.0
        self.pitch = 0.0

    def cycle(self):
        self.view = self.VIEWS[(self.VIEWS.index(self.view) + 1) % len(self.VIEWS)]
        return self.view

    def update(self, now, target=None):
        if target is not None:
            self.target = 0.92 * self.target + 0.08 * np.asarray(target, np.float64)
        goals = {
            "orbit": (math.radians(38) * math.sin(now * 2 * math.pi / 14.0), math.radians(12)),
            "front": (0.0, 0.0),
            "side": (math.radians(75), math.radians(8)),
            "top": (math.radians(10), math.radians(62)),
        }
        gy, gp = goals[self.view]
        self.yaw += (gy - self.yaw) * 0.12
        self.pitch += (gp - self.pitch) * 0.12

    def projector(self, width, height, eye_offset=0.0):
        """Returns project(points (N,3)) -> (uv (N,2) float, depth (N,))."""
        R = _rot(self.yaw, self.pitch)
        dist = max(250.0, float(self.target[2]))
        f = 0.85 * width
        cx, cy = width / 2.0, height / 2.0
        shift = f * eye_offset / dist  # zero parallax at the target

        def project(points):
            p = (np.asarray(points, np.float64).reshape(-1, 3) - self.target) @ R.T
            p[:, 2] += dist
            z = np.maximum(p[:, 2], 30.0)
            u = f * (p[:, 0] + eye_offset) / z + cx - shift
            v = f * p[:, 1] / z + cy
            return np.stack([u, v], axis=1), z

        return project, f


def _pt(uv):
    return int(round(uv[0])), int(round(uv[1]))


def draw_scene(img, project, f, hands, orbs, floor_y, mono=False, now=0.0):
    """Draw everything into img (BGR, or single channel when mono)."""
    def col(c):
        return int(0.3 * c[2] + 0.59 * c[1] + 0.11 * c[0]) if mono else c

    target = project(np.zeros((1, 3)))  # unused, keeps API symmetrical
    del target
    # Floor grid.
    xs = np.arange(-500, 501, 100)
    zc = 550.0
    if hands:
        zc = float(np.mean([h["xyz"][9][2] for h in hands]))
    zs = np.arange(zc - 400, zc + 401, 100)
    for x in xs:
        uv, z = project(np.array([[x, floor_y, zs[0]], [x, floor_y, zs[-1]]]))
        cv2.line(img, _pt(uv[0]), _pt(uv[1]), col((90, 70, 40)), 1, cv2.LINE_AA)
    for zz in zs:
        uv, z = project(np.array([[xs[0], floor_y, zz], [xs[-1], floor_y, zz]]))
        cv2.line(img, _pt(uv[0]), _pt(uv[1]), col((90, 70, 40)), 1, cv2.LINE_AA)

    # Orbs, far ones first.
    if orbs:
        centres = np.array([o["pos"] for o in orbs])
        uv, z = project(centres)
        for i in np.argsort(-z):
            o = orbs[i]
            r = max(3, int(f * o["r"] / z[i]))
            c = o["color"]
            if o.get("flash", 0) > 0:
                c = (255, 255, 255)
            shadow_uv, _ = project(np.array([[o["pos"][0], floor_y, o["pos"][2]]]))
            cv2.ellipse(img, _pt(shadow_uv[0]), (r, max(2, r // 3)), 0, 0, 360, col((40, 40, 40)), -1, cv2.LINE_AA)
            pulse = 1.0 + 0.06 * math.sin(now * 3 + i)
            cv2.circle(img, _pt(uv[i]), int(r * pulse), col(c), 2, cv2.LINE_AA)
            cv2.circle(img, _pt(uv[i]), max(2, int(r * 0.35)), col(c), -1, cv2.LINE_AA)

    # Hands: shadows, then bones with depth-based thickness, then fingertips.
    for hand in hands:
        pts = np.asarray(hand["xyz"], np.float64)
        shadow = pts.copy()
        shadow[:, 1] = floor_y
        suv, _ = project(shadow)
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, _pt(suv[a]), _pt(suv[b]), col((50, 50, 50)), 3, cv2.LINE_AA)
        uv, z = project(pts)
        base = (255, 230, 120) if not hand.get("pinch") else (120, 255, 255)
        for a, b in HAND_CONNECTIONS:
            zz = (z[a] + z[b]) / 2.0
            thick = max(1, int(f * 9.0 / zz))
            cv2.line(img, _pt(uv[a]), _pt(uv[b]), col(base), thick, cv2.LINE_AA)
        for i in TIPS:
            r = max(2, int(f * 9.0 / z[i]))
            cv2.circle(img, _pt(uv[i]), r, col((80, 255, 255)), -1, cv2.LINE_AA)
        # Drop line from the index tip to the floor shows height clearly.
        cv2.line(img, _pt(uv[8]), _pt(suv[8]), col((70, 120, 120)), 1, cv2.LINE_AA)


def render(width, height, hands, orbs, camera, anaglyph=False, now=0.0):
    hands = [h for h in hands if h.get("xyz")]
    floor_y = 260.0
    if hands:
        floor_y = float(max(np.asarray(h["xyz"])[:, 1].max() for h in hands)) + 120.0
        floor_y = max(floor_y, camera.target[1] + 180.0)
    if not anaglyph:
        img = np.zeros((height, width, 3), np.uint8)
        project, f = camera.projector(width, height)
        draw_scene(img, project, f, hands, orbs, floor_y, now=now)
        glow = cv2.GaussianBlur(cv2.resize(img, (width // 2, height // 2)), (0, 0), 4)
        return cv2.add(img, cv2.resize(glow, (width, height)))
    eye = 32.0
    left = np.zeros((height, width), np.uint8)
    right = np.zeros((height, width), np.uint8)
    for img, off in ((left, eye), (right, -eye)):
        project, f = camera.projector(width, height, eye_offset=off)
        draw_scene(img, project, f, hands, orbs, floor_y, mono=True, now=now)
    # Red lens on the left eye, cyan on the right.
    return cv2.merge([right, right, left])
