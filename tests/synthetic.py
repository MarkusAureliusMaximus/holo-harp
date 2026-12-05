"""Synthetic hands and cameras for tests. No webcam needed."""

import math

import cv2
import numpy as np

from src.stereo import StereoCalibration, intrinsics_from_fov

# Right hand, palm to the camera, fingers up (y down is positive). Millimetres.
HAND_MM = np.array([
    (0, 0, 0),
    (-25, -20, -5), (-45, -40, -10), (-60, -60, -12), (-72, -78, -14),
    (-22, -85, 0), (-26, -125, 0), (-28, -150, 0), (-30, -172, 0),
    (0, -90, 0), (0, -135, 0), (0, -162, 0), (0, -186, 0),
    (20, -85, 0), (24, -125, 0), (26, -150, 0), (28, -170, 0),
    (38, -75, 0), (45, -105, 0), (50, -125, 0), (54, -142, 0),
], dtype=np.float64)


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    r, _ = cv2.Rodrigues(np.array([pitch, yaw, roll], np.float64))
    return r


def pinched_hand():
    """Thumb tip moved onto the index tip."""
    pts = HAND_MM.copy()
    pts[4] = pts[8] + np.array([6.0, 4.0, 0.0])
    pts[3] = (pts[2] + pts[4]) / 2
    return pts


def place(hand_mm, centre, yaw=0.0, pitch=0.0, roll=0.0):
    """Rotate about the palm centre and put the palm centre at `centre` (mm)."""
    palm = hand_mm[[0, 5, 9, 13, 17]].mean(axis=0)
    return (hand_mm - palm) @ rot(yaw, pitch, roll).T + np.asarray(centre, np.float64)


def world_of(xyz_mm):
    """What MediaPipe world landmarks look like: metres, centred on the hand, camera-aligned axes."""
    return (xyz_mm - xyz_mm.mean(axis=0)) / 1000.0


def stereo_rig(baseline_mm=160.0, toe_deg=8.0, size=(1280, 720)):
    """Camera 2 sits baseline_mm to the right of camera 1, turned toe_deg inward."""
    K = intrinsics_from_fov(size[0], size[1], 78.0)
    R = rot(yaw=-math.radians(toe_deg))
    C2 = np.array([baseline_mm, 0.0, 0.0])
    T = -R @ C2
    return StereoCalibration(K, np.zeros(5), K, np.zeros(5), R, T, size, size, method="synthetic")


def project(calib, xyz, cam=1, noise=0.0, rng=None):
    uv = calib.project(xyz, cam)
    if noise:
        rng = rng or np.random.default_rng(0)
        uv = uv + rng.normal(0, noise, uv.shape)
    return uv


def to_detection(uv, size, world=None, label="Right"):
    w, h = size
    pts = [(float(u) / w, float(v) / h, 0.0) for u, v in uv]
    det = {"label": label, "pts": pts, "world": None if world is None else world.tolist()}
    return det
