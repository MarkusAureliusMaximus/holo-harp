"""Stereo, depth, 3D pinch, calibration and 3D-view tests on synthetic data."""

import math
import os
import tempfile
import unittest

import cv2
import numpy as np

from synthetic import (HAND_MM, pinched_hand, place, project, stereo_rig, to_detection, world_of)
from src.calibration import CalibrationWizard
from src.depth import DepthRange, PokeDetector, mono_xyz
from src.depth_bubbles import DepthBubbleGame
from src.hand_tracker import HandPipeline
from src.holo_lab import HoloLab
from src.stereo import (StereoCalibration, board_points, calibrate_from_board, calibrate_from_hands,
                        find_board, intrinsics_from_fov, make_checkerboard_png)
from src.view3d import OrbitCamera, render

SIZE = (1280, 720)


def random_poses(n, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        centre = (rng.uniform(-200, 200), rng.uniform(-120, 120), rng.uniform(400, 800))
        yield place(HAND_MM, centre, yaw=rng.uniform(-0.6, 0.6), pitch=rng.uniform(-0.4, 0.4),
                    roll=rng.uniform(-0.5, 0.5))


class TriangulationTests(unittest.TestCase):
    def test_known_rig_triangulates_to_millimetres(self):
        calib = stereo_rig()
        rng = np.random.default_rng(1)
        for xyz in random_poses(20):
            uv1 = project(calib, xyz, 1, noise=0.7, rng=rng)
            uv2 = project(calib, xyz, 2, noise=0.7, rng=rng)
            est = calib.triangulate(uv1, uv2)
            err = np.linalg.norm(est - xyz, axis=1)
            self.assertLess(float(np.median(err)), 6.0)

    def test_hands_are_paired_even_when_listed_in_a_different_order(self):
        calib = stereo_rig()
        a = place(HAND_MM, (-150, 0, 550))
        b = place(HAND_MM, (170, 30, 650))
        h1 = [project(calib, a, 1), project(calib, b, 1)]
        h2 = [project(calib, b, 2), project(calib, a, 2)]
        matches = calib.match_hands(h1, h2)
        self.assertEqual(set(matches), {0, 1})
        self.assertLess(np.linalg.norm(matches[0][0][9] - a[9]), 5.0)
        self.assertLess(np.linalg.norm(matches[1][0][9] - b[9]), 5.0)

    def test_save_and_load_round_trip(self):
        calib = stereo_rig()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "calib.yaml")
            calib.save(path)
            again = StereoCalibration.load(path)
        self.assertAlmostEqual(again.baseline_mm, calib.baseline_mm, places=6)
        np.testing.assert_allclose(again.R, calib.R)

    def test_missing_or_broken_file_means_no_stereo(self):
        self.assertIsNone(StereoCalibration.load("/nonexistent/file.yaml"))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.yaml")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("K1: [1, 2\n")
            self.assertIsNone(StereoCalibration.load(path))


class CalibrationTests(unittest.TestCase):
    def test_quick_hand_calibration_recovers_the_rig(self):
        truth = stereo_rig(baseline_mm=160.0, toe_deg=8.0)
        rng = np.random.default_rng(2)
        samples = []
        for xyz in random_poses(60, seed=3):
            uv1 = project(truth, xyz, 1, noise=1.0, rng=rng)
            uv2 = project(truth, xyz, 2, noise=1.0, rng=rng)
            # MediaPipe's metric hand size is only an estimate: +/- 8 % per frame.
            world = world_of(xyz) * rng.uniform(0.92, 1.08)
            samples.append((uv1, uv2, world))
        calib, report = calibrate_from_hands(samples, SIZE, SIZE)
        self.assertIsNotNone(calib, report)
        self.assertAlmostEqual(calib.baseline_mm, 160.0, delta=16.0)
        angle = math.degrees(np.arccos((np.trace(calib.R.T @ truth.R) - 1) / 2))
        self.assertLess(angle, 2.0)
        xyz = place(HAND_MM, (50, 20, 600))
        est = calib.triangulate(project(truth, xyz, 1), project(truth, xyz, 2))
        self.assertAlmostEqual(float(est[9, 2]), 600.0 + (xyz[9, 2] - 600.0), delta=60.0)

    def test_quick_calibration_refuses_garbage(self):
        rng = np.random.default_rng(0)
        samples = [(rng.uniform(0, 1280, (21, 2)), rng.uniform(0, 1280, (21, 2)), world_of(HAND_MM))
                   for _ in range(40)]
        calib, report = calibrate_from_hands(samples, SIZE, SIZE)
        self.assertIsNone(calib)
        self.assertIn("error", report)

    def test_checkerboard_calibration_is_precise(self):
        truth = stereo_rig(baseline_mm=140.0, toe_deg=5.0)
        obj = board_points(9, 6, 25.0)
        rng = np.random.default_rng(4)
        c1, c2 = [], []
        for _ in range(15):
            R = cv2.Rodrigues(rng.uniform(-0.45, 0.45, 3))[0]
            t = np.array([rng.uniform(-120, 0), rng.uniform(-80, 0), rng.uniform(450, 750)])
            pts = obj @ R.T + t
            c1.append(project(truth, pts, 1, 0.2, rng).reshape(-1, 1, 2).astype(np.float32))
            c2.append(project(truth, pts, 2, 0.2, rng).reshape(-1, 1, 2).astype(np.float32))
        calib, report = calibrate_from_board(c1, c2, SIZE, SIZE, 9, 6, 25.0)
        self.assertIsNotNone(calib, report)
        self.assertAlmostEqual(calib.baseline_mm, 140.0, delta=3.0)
        self.assertLess(report["rms_px"], 1.0)

    def test_checkerboard_is_found_in_a_picture(self):
        with tempfile.TemporaryDirectory() as tmp:
            board = make_checkerboard_png(os.path.join(tmp, "b.png"), dpi=60)
        frame = np.full((720, 1280), 200, np.uint8)
        small = cv2.resize(board, (board.shape[1] * 2 // 3, board.shape[0] * 2 // 3))
        frame[100:100 + small.shape[0], 200:200 + small.shape[1]] = small
        corners = find_board(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), 8, 5)
        self.assertIsNotNone(corners)
        self.assertEqual(len(corners), 40)

    def test_wizard_quick_mode_finishes_with_a_calibration(self):
        truth = stereo_rig()
        wiz = CalibrationWizard("hands", {"stereo": {"hand_samples": 40}})
        rng = np.random.default_rng(5)
        frame = np.zeros((720, 1280, 3), np.uint8)
        t = 0.0
        for xyz in random_poses(400, seed=6):
            t += 0.15
            uv1 = project(truth, xyz, 1, 0.8, rng)
            uv2 = project(truth, xyz, 2, 0.8, rng)
            if not (np.all((uv1 > 0) & (uv1 < SIZE)) and np.all((uv2 > 0) & (uv2 < SIZE))):
                continue
            raw = {"frames": (frame, frame), "sizes": (SIZE, SIZE),
                   "dets": ([to_detection(uv1, SIZE, world_of(xyz))], [to_detection(uv2, SIZE, world_of(xyz))])}
            if wiz.update(raw, t) != "collecting":
                break
        self.assertEqual(wiz.state, "done", wiz.report)
        self.assertAlmostEqual(wiz.result.baseline_mm, truth.baseline_mm, delta=25.0)
        out = wiz.render(raw, 1280, 720, t)
        self.assertEqual(out.shape, (720, 1280, 3))


class DepthTests(unittest.TestCase):
    def test_one_camera_depth_from_hand_size(self):
        K = intrinsics_from_fov(1280, 720)
        calib = stereo_rig()
        for xyz in random_poses(15, seed=7):
            uv = project(calib, xyz, 1)
            est = mono_xyz(uv, world_of(xyz), K)
            self.assertLess(abs(est[9, 2] - xyz[9, 2]) / xyz[9, 2], 0.06)

    def test_poke_fires_once_for_a_push(self):
        poke = PokeDetector(push_mm=45)
        fired = [poke.update((0, 0, 600 - max(0, i - 5) * 12), i / 30.0) for i in range(15)]
        self.assertEqual(sum(fired), 1)

    def test_slow_drift_and_sideways_swipes_are_not_pokes(self):
        drift = PokeDetector(push_mm=45)
        self.assertFalse(any(drift.update((0, 0, 600 - i * 1.5), i / 30.0) for i in range(60)))
        swipe = PokeDetector(push_mm=45)
        self.assertFalse(any(swipe.update((i * 40, 0, 600 - i * 6), i / 30.0) for i in range(12)))

    def test_depth_range_layers(self):
        rng = DepthRange(400, 700, auto=False)
        self.assertEqual(rng.layer(420, 3)[0], 0)
        self.assertEqual(rng.layer(550, 3)[0], 1)
        self.assertEqual(rng.layer(690, 3)[0], 2)


class Pinch3DTests(unittest.TestCase):
    def _feed(self, pipe, xyz_frames, stereo=False):
        calib = stereo_rig()
        out = None
        for i, xyz in enumerate(xyz_frames):
            uv = project(calib, xyz, 1)
            det = to_detection(uv, SIZE, world_of(xyz))
            if stereo:
                det["xyz"] = xyz
            out = pipe.update([det], SIZE[0], SIZE[1], i / 30.0)
        return out[0]

    def test_twisted_hand_with_thumb_hiding_index_is_not_a_pinch(self):
        # Thumb tip sits right in front of the index tip on screen, but 6 cm closer to the camera.
        hand = HAND_MM.copy()
        hand[4] = hand[8] + np.array([3.0, 3.0, -60.0])
        xyz = place(hand, (0, 0, 550))
        pipe = HandPipeline()
        out = self._feed(pipe, [xyz] * 6)
        self.assertLess(out["pinch_ratio_2d"], 0.2)  # looks pinched in 2D...
        self.assertFalse(out["pinch"])  # ...but it is not.

    def test_real_pinch_needs_two_frames(self):
        pipe = HandPipeline({"tracking": {"smoothing": False}})
        open_xyz = place(HAND_MM, (0, 0, 550))
        pinch_xyz = place(pinched_hand(), (0, 0, 550))
        out = self._feed(pipe, [open_xyz, open_xyz, pinch_xyz])
        self.assertFalse(out["pinch"])  # one frame is not enough (glitch protection)
        out = self._feed(pipe, [pinch_xyz])
        self.assertTrue(out["pinch"])

    def test_one_frame_glitch_does_not_release(self):
        pipe = HandPipeline({"tracking": {"smoothing": False}})
        open_xyz = place(HAND_MM, (0, 0, 550))
        pinch_xyz = place(pinched_hand(), (0, 0, 550))
        self._feed(pipe, [pinch_xyz] * 3)
        out = self._feed(pipe, [open_xyz])
        self.assertTrue(out["pinch"])
        out = self._feed(pipe, [open_xyz])
        self.assertFalse(out["pinch"])

    def test_edge_on_palm_cannot_start_a_pinch(self):
        pipe = HandPipeline({"tracking": {"smoothing": False}})
        xyz = place(pinched_hand(), (0, 0, 550), yaw=math.radians(88))
        out = self._feed(pipe, [xyz] * 4)
        self.assertTrue(out["edge_on"])
        self.assertFalse(out["pinch"])

    def test_stereo_depth_and_poke_reach_the_hand(self):
        pipe = HandPipeline({"tracking": {"smoothing": False}})
        frames = [place(HAND_MM, (0, 0, 600 - max(0, i - 4) * 15)) for i in range(12)]
        calib = stereo_rig()
        pokes = 0
        for i, xyz in enumerate(frames):
            det = to_detection(project(calib, xyz, 1), SIZE, world_of(xyz))
            det["xyz"] = xyz
            hand = pipe.update([det], SIZE[0], SIZE[1], i / 30.0)[0]
            pokes += hand["poke"]
        self.assertEqual(hand["depth_source"], "stereo")
        self.assertAlmostEqual(hand["depth"], frames[-1][8, 2], delta=1.0)
        self.assertEqual(pokes, 1)

    def test_one_camera_still_gets_depth(self):
        pipe = HandPipeline()
        out = self._feed(pipe, [place(HAND_MM, (0, 0, 600))] * 3)
        self.assertEqual(out["depth_source"], "mono")
        self.assertAlmostEqual(out["depth"], place(HAND_MM, (0, 0, 600))[8, 2], delta=40.0)


class DepthGameTests(unittest.TestCase):
    def _hand(self, x, y, depth):
        lm = [(x, y + 150, 0.0)] * 21
        lm[8] = (x, y, 0.0)
        return {"id": "h", "landmarks": lm, "depth": depth, "depth_source": "stereo", "predicted": False}

    def test_bubble_only_pops_at_its_depth(self):
        game = DepthBubbleGame({"depth": {"range_auto": False, "near_mm": 400, "far_mm": 700}}, seed=1)
        game.start(0.0)
        game.ready_at = 0.0
        far_bubble = {"x": 300, "y": 300, "r": 40, "vy": 0, "wobble": 0, "kind": "note",
                      "note": ("C4", 261.63), "color": (255, 0, 0), "born": 0, "layer": 2}
        game.bubbles = [dict(far_bubble)]
        events = game.update([self._hand(300, 300, 420)], 1280, 720, 0.1)
        self.assertEqual(game.popped, 0)
        self.assertIn("FARTHER!", [e.get("name") for e in events])
        game.update([self._hand(300, 300, 680)], 1280, 720, 0.2)
        self.assertEqual(game.popped, 1)
        self.assertEqual(game.view(0.2)["instrument"], "depth")

    def test_lab_orb_touch_in_3d(self):
        lab = HoloLab(seed=2)
        lab.update([], 0.0)
        orb = lab.orbs[0]
        pos = np.asarray(orb["pos"])
        hand_xyz = place(HAND_MM, pos)
        hand_xyz += pos - hand_xyz[8]  # index tip on the orb
        events = lab.update([{"xyz": hand_xyz.tolist(), "predicted": False}], 0.1)
        self.assertEqual(lab.touched, 1)
        self.assertEqual(events[0]["type"], "orb")
        far = hand_xyz + np.array([0, 0, 400.0])
        lab2 = HoloLab(seed=2)
        lab2.update([], 0.0)
        lab2.update([{"xyz": far.tolist(), "predicted": False}], 0.1)
        self.assertEqual(lab2.touched, 0)

    def test_3d_view_and_anaglyph_render(self):
        cam = OrbitCamera()
        hand = {"xyz": place(HAND_MM, (0, 0, 550)).tolist(), "pinch": False}
        orbs = [{"pos": [50, 0, 600], "r": 40, "color": (255, 0, 0)}]
        img = render(640, 360, [hand], orbs, cam)
        self.assertEqual(img.shape, (360, 640, 3))
        self.assertGreater(int(img.max()), 100)
        ana = render(640, 360, [hand], orbs, cam, anaglyph=True)
        # Left and right eye pictures differ, so red and cyan channels differ.
        self.assertGreater(int(np.abs(ana[:, :, 2].astype(int) - ana[:, :, 0].astype(int)).max()), 50)
        for _ in range(3):
            cam.cycle()
            cam.update(1.0)
            render(320, 180, [hand], orbs, cam)


if __name__ == "__main__":
    unittest.main()


class AppStereoFlowTests(unittest.TestCase):
    def _app(self):
        from src.audio_synth import Synth
        from src.main import App
        from src.progress import Progress
        return App({}, Synth(enabled=False), Progress(None))

    def test_setup_button_only_with_two_cameras(self):
        app = self._app()
        self.assertNotIn("calibrate", [b.id for b in app.menu.buttons])
        app.key(ord("s"), 0.0)
        self.assertEqual(app.screen, "menu")
        app.set_stereo_status("uncalibrated")
        self.assertIn("calibrate", [b.id for b in app.menu.buttons])
        app.key(ord("S"), 1.0)
        self.assertEqual((app.screen, app.calibrate_mode), ("calibrate", "board"))
        self.assertEqual(app.step((1280, 720), [], 1.1)["instrument"], "calibrate")
        app.key(ord("m"), 2.0)
        self.assertEqual(app.screen, "menu")

    def test_depth_and_lab_screens_run_with_one_camera_depth(self):
        from src.hologram_renderer import HologramRenderer

        app = self._app()
        renderer = HologramRenderer()
        pipe = HandPipeline()
        calib = stereo_rig()
        frame = np.zeros((720, 1280, 3), np.uint8)
        for key, inst in ((ord("5"), "depth"), (ord("6"), "lab")):
            app.key(key, 0.0)
            for i in range(40):
                xyz = place(HAND_MM, (100 * math.sin(i / 6), 0, 550 + 100 * math.sin(i / 9)))
                hands = pipe.update([to_detection(project(calib, xyz, 1), SIZE, world_of(xyz))], 1280, 720, i / 30)
                scene = app.step((1280, 720), hands, i / 30, 1 / 30)
                out = renderer.render(frame, scene, hands, i / 30)
            self.assertEqual(scene["instrument"], inst)
            self.assertEqual(out.shape, frame.shape)
        app.key(ord("a"), 2.0)
        app.key(ord("v"), 2.0)
        self.assertTrue(app.lab.anaglyph)
        self.assertEqual(app.lab.camera.view, "front")
