"""Stereo geometry for two webcams: calibration, triangulation, hand matching.

Everything works in the mirrored picture the player sees. A mirrored image
is just the image of a mirrored world, which is still a rigid scene, so
calibration and triangulation are valid as long as calibration also used
mirrored frames (it does). Units are millimetres in the primary camera's frame:
x right, y down, z away from the camera.

Two ways to calibrate:
- Quick (no printing): wave one open hand around. The same 21 landmarks seen by
  both cameras give the relative pose (essential matrix). The scale comes
  from MediaPipe's metric hand model, so it is roughly right (+/- 15 %).
- Precise: show a printed checkerboard. Full OpenCV stereo calibration.
"""

import datetime
import itertools
import math
import os

import cv2
import numpy as np
import yaml

PALM_BONES = ((0, 5), (0, 9), (0, 13), (0, 17), (5, 17), (5, 9), (9, 13), (13, 17))


def intrinsics_from_fov(width, height, fov_diag_deg=78.0):
    """Pinhole camera matrix from the diagonal field of view (Logitech C920/C922: 78 deg)."""
    diag = math.hypot(width, height)
    f = (diag / 2.0) / math.tan(math.radians(fov_diag_deg) / 2.0)
    return np.array([[f, 0, (width - 1) / 2.0], [0, f, (height - 1) / 2.0], [0, 0, 1]], dtype=np.float64)


class StereoCalibration:
    def __init__(self, K1, D1, K2, D2, R, T, size1, size2, method="", rms=None, extra=None):
        self.K1 = np.asarray(K1, np.float64).reshape(3, 3)
        self.D1 = np.asarray(D1, np.float64).reshape(-1)
        self.K2 = np.asarray(K2, np.float64).reshape(3, 3)
        self.D2 = np.asarray(D2, np.float64).reshape(-1)
        self.R = np.asarray(R, np.float64).reshape(3, 3)
        self.T = np.asarray(T, np.float64).reshape(3)
        self.size1 = tuple(int(v) for v in size1)
        self.size2 = tuple(int(v) for v in size2)
        self.method = method
        self.rms = None if rms is None else float(rms)
        self.extra = dict(extra or {})
        self.P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        self.P2 = np.hstack([self.R, self.T.reshape(3, 1)])

    @property
    def baseline_mm(self):
        return float(np.linalg.norm(self.T))

    # --- persistence -----------------------------------------------------------
    def to_dict(self):
        data = {
            "method": self.method,
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "size1": list(self.size1),
            "size2": list(self.size2),
            "K1": self.K1.tolist(),
            "D1": self.D1.tolist(),
            "K2": self.K2.tolist(),
            "D2": self.D2.tolist(),
            "R": self.R.tolist(),
            "T_mm": self.T.tolist(),
            "baseline_mm": round(self.baseline_mm, 1),
            "rms_px": None if self.rms is None else round(self.rms, 3),
        }
        data.update(self.extra)
        return data

    @classmethod
    def from_dict(cls, data):
        extra = {k: v for k, v in data.items() if k not in
                 {"method", "created", "size1", "size2", "K1", "D1", "K2", "D2", "R", "T_mm", "baseline_mm", "rms_px"}}
        return cls(data["K1"], data["D1"], data["K2"], data["D2"], data["R"], data["T_mm"],
                   data["size1"], data["size2"], data.get("method", ""), data.get("rms_px"), extra)

    def save(self, path):
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write("# Stereo calibration written by Holo Playground. Delete this file to recalibrate.\n")
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        if not path or not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
            return cls.from_dict(data)
        except Exception:
            return None

    # --- geometry --------------------------------------------------------------
    def _normalise(self, pts, K, D):
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(pts, K, D).reshape(-1, 2)

    def triangulate(self, pts1, pts2):
        """pixel points (N,2) in each camera -> (N,3) millimetres in camera 1."""
        n1 = self._normalise(pts1, self.K1, self.D1)
        n2 = self._normalise(pts2, self.K2, self.D2)
        X = cv2.triangulatePoints(self.P1, self.P2, n1.T, n2.T)
        w = X[3]
        w = np.where(np.abs(w) < 1e-12, 1e-12, w)
        return (X[:3] / w).T

    def project(self, xyz, cam=1):
        xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
        if cam == 1:
            rvec, tvec, K, D = np.zeros(3), np.zeros(3), self.K1, self.D1
        else:
            rvec, tvec, K, D = cv2.Rodrigues(self.R)[0].reshape(3), self.T, self.K2, self.D2
        pts, _ = cv2.projectPoints(xyz, rvec, tvec, K, D)
        return pts.reshape(-1, 2)

    def reprojection_error(self, xyz, pts1, pts2):
        e1 = np.linalg.norm(self.project(xyz, 1) - np.asarray(pts1, np.float64).reshape(-1, 2), axis=1)
        e2 = np.linalg.norm(self.project(xyz, 2) - np.asarray(pts2, np.float64).reshape(-1, 2), axis=1)
        return float(np.mean(np.concatenate([e1, e2])))

    def match_hands(self, hands1, hands2, max_error_px=40.0):
        """Pair hands seen by both cameras. hands*: lists of (N,2) pixel arrays.

        Returns {index_in_cam1: (xyz (N,3) mm, reprojection error px)}.
        """
        if not hands1 or not hands2:
            return {}
        costs = {}
        for i, a in enumerate(hands1):
            for j, b in enumerate(hands2):
                xyz = self.triangulate(a, b)
                if np.median(xyz[:, 2]) <= 0:
                    continue
                err = self.reprojection_error(xyz, a, b)
                if err <= max_error_px:
                    costs[(i, j)] = (err, xyz)
        best, best_cost = {}, None
        idx1 = list(range(len(hands1)))
        for perm in itertools.permutations(range(len(hands2)), min(len(hands1), len(hands2))):
            for subset in itertools.combinations(idx1, len(perm)):
                pairs = [(i, j) for i, j in zip(subset, perm) if (i, j) in costs]
                # Prefer more matches, then lower error.
                cost = (-len(pairs), sum(costs[p][0] for p in pairs))
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best = {i: (costs[(i, j)][1], costs[(i, j)][0]) for i, j in pairs}
        return best


# --- quick calibration from hands --------------------------------------------------

def calibrate_from_hands(samples, size1, size2, fov_deg=78.0, ransac_px=2.5):
    """samples: list of (pts1 (21,2) px, pts2 (21,2) px, world (21,3) metres).

    Returns (StereoCalibration, report dict) or (None, report) on failure.
    """
    report = {"samples": len(samples)}
    if len(samples) < 12:
        report["error"] = "not enough hand views"
        return None, report
    K1 = intrinsics_from_fov(size1[0], size1[1], fov_deg)
    K2 = intrinsics_from_fov(size2[0], size2[1], fov_deg)
    D = np.zeros(5)
    p1 = np.vstack([np.asarray(s[0], np.float64) for s in samples])
    p2 = np.vstack([np.asarray(s[1], np.float64) for s in samples])
    n1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), K1, D).reshape(-1, 2)
    n2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), K2, D).reshape(-1, 2)
    thresh = ransac_px / K1[0, 0]
    E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=thresh)
    if E is None or E.shape != (3, 3):
        report["error"] = "could not find the camera geometry - move the hand around more"
        return None, report
    inliers, R, t, _mask = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask)
    report["inlier_ratio"] = float(inliers) / len(n1)
    if report["inlier_ratio"] < 0.5:
        report["error"] = "views did not agree - are both cameras looking at the same space?"
        return None, report
    unit = StereoCalibration(K1, D, K2, D, R, t.reshape(3), size1, size2)
    ratios = []
    for pts1, pts2, world in samples:
        xyz = unit.triangulate(pts1, pts2)
        w = np.asarray(world, np.float64)
        tri = sum(np.linalg.norm(xyz[a] - xyz[b]) for a, b in PALM_BONES)
        met = sum(np.linalg.norm(w[a] - w[b]) for a, b in PALM_BONES) * 1000.0
        if tri > 1e-9 and np.median(xyz[:, 2]) > 0:
            ratios.append(met / tri)
    if len(ratios) < 6:
        report["error"] = "hand was behind a camera in most views"
        return None, report
    scale = float(np.median(ratios))
    calib = StereoCalibration(K1, D, K2, D, R, t.reshape(3) * scale, size1, size2, method="hands",
                              extra={"fov_deg": fov_deg})
    errs = [calib.reprojection_error(calib.triangulate(a, b), a, b) for a, b, _w in samples]
    calib.rms = float(np.median(errs))
    report.update({"baseline_mm": calib.baseline_mm, "reproj_px": calib.rms,
                   "scale_spread": float(np.std(ratios) / scale)})
    if calib.rms > 12.0:
        report["error"] = f"too inaccurate ({calib.rms:.1f} px) - keep the hand steadier and try again"
        return None, report
    return calib, report


# --- precise calibration from a checkerboard ---------------------------------------

def board_points(cols, rows, square_mm):
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return obj


def find_board(frame, cols, rows, work_width=640):
    """Fast checkerboard search on a small copy, refined at full resolution. Returns (N,1,2) or None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    scale = min(1.0, work_width / float(gray.shape[1]))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(small, (cols, rows), flags)
    if not found:
        return None
    corners = corners / scale
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (7, 7), (-1, -1), criteria)
    return corners


def calibrate_from_board(corners1, corners2, size1, size2, cols, rows, square_mm):
    """corners*: lists of (N,1,2) arrays found in the same views. Returns (calib, report)."""
    report = {"views": len(corners1)}
    if len(corners1) < 8:
        report["error"] = "need at least 8 checkerboard views"
        return None, report
    obj = [board_points(cols, rows, square_mm)] * len(corners1)
    c1 = [np.asarray(c, np.float32) for c in corners1]
    c2 = [np.asarray(c, np.float32) for c in corners2]
    rms1, K1, D1, _r, _t = cv2.calibrateCamera(obj, c1, tuple(size1), None, None)
    rms2, K2, D2, _r, _t = cv2.calibrateCamera(obj, c2, tuple(size2), None, None)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms, K1, D1, K2, D2, R, T, _E, _F = cv2.stereoCalibrate(
        obj, c1, c2, K1, D1, K2, D2, tuple(size1), criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC)
    calib = StereoCalibration(K1, D1, K2, D2, R, T.reshape(3), size1, size2, method="checkerboard", rms=rms,
                              extra={"square_mm": square_mm, "board": [cols, rows],
                                     "rms_cam1": round(float(rms1), 3), "rms_cam2": round(float(rms2), 3)})
    report.update({"rms_px": float(rms), "baseline_mm": calib.baseline_mm})
    if rms > 2.5:
        report["error"] = f"calibration error too high ({rms:.2f} px) - hold the board flat and still"
        return None, report
    return calib, report


def make_checkerboard_png(path, cols=8, rows=5, square_mm=25.0, dpi=300):
    """Printable board with (cols x rows) inner corners. Print at 100 % / actual size."""
    px_per_mm = dpi / 25.4
    sq = int(round(square_mm * px_per_mm))
    margin = int(round(10 * px_per_mm))
    w = (cols + 1) * sq + 2 * margin
    h = (rows + 1) * sq + 2 * margin + int(14 * px_per_mm)
    img = np.full((h, w), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                y0, x0 = margin + r * sq, margin + c * sq
                img[y0:y0 + sq, x0:x0 + sq] = 0
    text = f"{cols}x{rows} inner corners, {square_mm:g} mm squares. Print at 100% (actual size). Tape flat to cardboard."
    cv2.putText(img, text, (margin, h - int(6 * px_per_mm)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3, cv2.LINE_AA)
    cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return img
