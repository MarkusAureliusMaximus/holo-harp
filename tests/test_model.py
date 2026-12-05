"""The hand model must be the vetted local file, and it must run without a camera."""

import hashlib
import unittest
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "hand_landmarker.task"
EXPECTED_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


class ModelTests(unittest.TestCase):
    def test_installed_mediapipe_has_no_uploader(self):
        root = Path(mp.__file__).resolve().parent
        binaries = [
            path
            for path in root.rglob("*")
            if path.suffix.lower() in {".pyd", ".dll", ".so"}
        ]
        self.assertTrue(binaries, "expected MediaPipe native binaries")
        for path in binaries:
            data = path.read_bytes()
            self.assertNotIn(b"play.googleapis.com", data, path.name)
            self.assertNotIn(b"clearcut", data, path.name)

    def test_model_hash_matches_the_official_bundle(self):
        digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_SHA256)

    def test_blank_frame_detects_no_hands(self):
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
        )
        landmarker = HandLandmarker.create_from_options(options)
        try:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=blank)
            result = landmarker.detect_for_video(image, 1)
            self.assertEqual(list(result.hand_landmarks or []), [])
        finally:
            landmarker.close()


if __name__ == "__main__":
    unittest.main()
