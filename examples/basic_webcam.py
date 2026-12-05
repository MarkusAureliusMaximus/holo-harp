"""Camera and hand-tracking check. Press q to quit. Video stays on this computer."""

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.hand_tracker import HandTracker


def main():
    tracker = HandTracker()
    print("Basic hand tracker. Press q to quit.")
    misses = 0
    try:
        while True:
            frame, hands = tracker.get_frame()
            if frame is None:
                misses += 1
                if misses > 45:
                    print("Camera stopped sending frames.")
                    break
                continue
            misses = 0
            cv2.putText(
                frame,
                f"hands {len(hands)}    q quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 180),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Basic Tracker", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        tracker.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
