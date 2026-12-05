"""On-screen stereo calibration for two webcams.

Quick (key s): hold up ONE open hand and move it slowly through the whole
play space - left, right, up, down, near and far. About 20 seconds.

Precise (key S, i.e. shift+s): hold the printed checkerboard
(docs/checkerboard_8x5_25mm.pdf) in view of both cameras and tilt it to
different angles. It snaps 15 pictures by itself.

The result goes to config/stereo_calibration.yaml. Calibrate again whenever
a camera moves.
"""

import time

import cv2
import numpy as np

from src.stereo import calibrate_from_board, calibrate_from_hands, find_board

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX


class CalibrationWizard:
    def __init__(self, mode, config=None):
        cfg = (config or {}).get("stereo", {})
        self.mode = mode  # "hands" or "board"
        self.fov = float(cfg.get("fov_deg", 78.0))
        self.cols = int(cfg.get("board_cols", 8))
        self.rows = int(cfg.get("board_rows", 5))
        self.square = float(cfg.get("square_mm", 25.0))
        self.need_views = int(cfg.get("board_views", 15))
        self.need_samples = int(cfg.get("hand_samples", 60))
        self.state = "collecting"
        self.samples = []
        self.bins = {}
        self.corners1 = []
        self.corners2 = []
        self.board_centres = []
        self.last_capture = 0.0
        self.flash_until = 0.0
        self.result = None
        self.report = {}
        self.finished_at = None
        self.sizes = None
        self.status = ""
        self.found = (None, None)
        self._frame_i = 0

    # --- progress ---------------------------------------------------------------
    @property
    def progress(self):
        if self.mode == "board":
            return min(1.0, len(self.corners1) / float(self.need_views))
        filled = len([b for b, n in self.bins.items() if n >= 2])
        return min(1.0, 0.6 * len(self.samples) / self.need_samples + 0.4 * min(1.0, filled / 10.0))

    def update(self, raw, now):
        if self.state != "collecting" or not raw:
            return self.state
        f1, f2 = raw.get("frames", (None, None))
        self.sizes = raw.get("sizes")
        if f1 is None or f2 is None:
            self.status = "Waiting for the second camera..."
            return self.state
        if self.mode == "board":
            self._update_board(f1, f2, now)
        else:
            self._update_hands(raw, f1, now)
        if self.progress >= 1.0:
            self._solve(now)
        return self.state

    def _update_hands(self, raw, f1, now):
        d1, d2 = raw.get("dets", ([], []))
        (w1, h1), (w2, h2) = self.sizes
        if len(d1) != 1 or len(d2) != 1:
            self.status = "Show ONE hand to both cameras" if (len(d1) > 1 or len(d2) > 1) else \
                "Hold up one open hand where both cameras can see it"
            return
        if d1[0].get("world") is None:
            return
        self.status = "Good - keep moving your hand everywhere, near and far"
        if now - self.last_capture < 0.1:
            return
        p1 = np.array([(p[0] * w1, p[1] * h1) for p in d1[0]["pts"]])
        p2 = np.array([(p[0] * w2, p[1] * h2) for p in d2[0]["pts"]])
        palm = float(np.linalg.norm(p1[0] - p1[9])) / h1
        key = (min(3, int(p1[0][0] / w1 * 4)), min(2, int(p1[0][1] / h1 * 3)), 0 if palm < 0.12 else 1 if palm < 0.2 else 2)
        if self.bins.get(key, 0) >= 10:
            self.status = "Now move to a part of the space you haven't covered"
            return
        self.bins[key] = self.bins.get(key, 0) + 1
        self.samples.append((p1, p2, np.asarray(d1[0]["world"])))
        self.last_capture = now

    def _update_board(self, f1, f2, now):
        self._frame_i += 1
        if self._frame_i % 2:  # board search is slow; every other frame is plenty
            return
        c1 = find_board(f1, self.cols, self.rows)
        c2 = find_board(f2, self.cols, self.rows) if c1 is not None else None
        self.found = (c1, c2)
        if c1 is None or c2 is None:
            self.status = "Hold the checkerboard so BOTH cameras see all of it"
            return
        if now - self.last_capture < 1.0:
            self.status = "Hold still..."
            return
        h, w = f1.shape[:2]
        centre = c1.reshape(-1, 2).mean(axis=0) / np.array([w, h])
        tilt = c1.reshape(-1, 2)
        span = np.ptp(tilt, axis=0) / np.array([w, h])
        sig = np.concatenate([centre, span])
        if any(np.linalg.norm(sig - s) < 0.07 for s in self.board_centres):
            self.status = "Move or tilt the board to a new spot"
            return
        self.board_centres.append(sig)
        self.corners1.append(c1)
        self.corners2.append(c2)
        self.last_capture = now
        self.flash_until = now + 0.2
        self.status = f"Got it! {len(self.corners1)}/{self.need_views}"

    def _solve(self, now):
        self.state = "solving"
        (s1, s2) = self.sizes
        if self.mode == "board":
            calib, report = calibrate_from_board(self.corners1, self.corners2, s1, s2, self.cols, self.rows, self.square)
        else:
            calib, report = calibrate_from_hands(self.samples, s1, s2, self.fov)
        self.result, self.report = calib, report
        self.state = "done" if calib is not None else "failed"
        self.finished_at = now

    # --- drawing ------------------------------------------------------------------
    def render(self, raw, width=1280, height=720, now=None):
        now = time.monotonic() if now is None else now
        out = np.zeros((height, width, 3), np.uint8)
        frames = raw.get("frames", (None, None)) if raw else (None, None)
        dets = raw.get("dets", ([], [])) if raw else ([], [])
        half_w = width // 2
        view_h = int(half_w * 9 / 16)
        top = 110
        for k, frame in enumerate(frames):
            x0 = k * half_w
            if frame is None:
                cv2.putText(out, "camera %d: no picture" % (k + 1), (x0 + 30, top + view_h // 2), FONT, 0.7,
                            (80, 80, 255), 2, cv2.LINE_AA)
                continue
            fh, fw = frame.shape[:2]
            small = cv2.resize(frame, (half_w, view_h))
            sx, sy = half_w / float(fw), view_h / float(fh)
            if self.mode == "board":
                corners = self.found[k] if k < len(self.found) else None
                if corners is not None:
                    cv2.drawChessboardCorners(small, (self.cols, self.rows), (corners * [sx, sy]).astype(np.float32), True)
            else:
                for d in (dets[k] if k < len(dets) else []):
                    for p in d["pts"]:
                        cv2.circle(small, (int(p[0] * half_w), int(p[1] * view_h)), 3, (80, 255, 255), -1)
            out[top:top + view_h, x0:x0 + half_w] = small
            cv2.putText(out, "CAMERA %d" % (k + 1), (x0 + 10, top - 10), FONT, 0.6, (200, 255, 230), 1, cv2.LINE_AA)
        if now < self.flash_until:
            out = cv2.addWeighted(out, 1.0, np.full_like(out, 255), 0.3, 0)

        title = "3D SETUP - QUICK (hand)" if self.mode == "hands" else "3D SETUP - PRECISE (checkerboard)"
        cv2.putText(out, title, (20, 42), FONT_BOLD, 1.0, (200, 255, 235), 2, cv2.LINE_AA)
        how = ("Hold ONE open hand up and move it slowly everywhere: left, right, up, down, near, far."
               if self.mode == "hands" else
               "Hold the printed checkerboard flat. Show it to both cameras at many spots and angles.")
        cv2.putText(out, how, (20, 76), FONT, 0.55, (220, 235, 230), 1, cv2.LINE_AA)

        y = top + view_h + 40
        bar_w = width - 80
        cv2.rectangle(out, (40, y), (40 + bar_w, y + 22), (120, 120, 120), 1)
        cv2.rectangle(out, (40, y), (40 + int(bar_w * self.progress), y + 22), (120, 255, 200), -1)
        if self.state == "collecting":
            msg = self.status
        elif self.state == "done":
            r = self.report
            msg = f"DONE!  cameras are {r.get('baseline_mm', 0):.0f} mm apart, accuracy {r.get('reproj_px', r.get('rms_px', 0)):.1f} px. 3D is ON."
        elif self.state == "failed":
            msg = "Did not work: " + self.report.get("error", "unknown") + "   (press s to try again)"
        else:
            msg = "Working it out..."
        color = (120, 255, 160) if self.state == "done" else (80, 120, 255) if self.state == "failed" else (255, 255, 255)
        cv2.putText(out, msg, (40, y + 62), FONT_BOLD, 0.7, color, 1, cv2.LINE_AA)
        cv2.putText(out, "Esc or m = cancel     s = quick setup     S (shift+s) = checkerboard setup",
                    (40, height - 20), FONT, 0.5, (190, 210, 200), 1, cv2.LINE_AA)
        return out
