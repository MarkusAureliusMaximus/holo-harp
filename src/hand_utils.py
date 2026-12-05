"""Small helpers that read a hand pose from 21 MediaPipe landmarks."""

import math

WRIST = 0
THUMB_TIP = 4
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_PIP = 14
RING_TIP = 16
PINKY_PIP = 18
PINKY_TIP = 20
FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_scale(landmarks):
    """Palm length in pixels, wrist to middle knuckle. Never below 1."""
    if len(landmarks) < 21:
        return 1.0
    return max(1.0, dist(landmarks[WRIST], landmarks[MIDDLE_MCP]))


def finger_extended(landmarks, tip, pip):
    """A finger is out when its tip is clearly farther from the wrist than its middle joint."""
    wrist = landmarks[WRIST]
    return dist(wrist, landmarks[tip]) > dist(wrist, landmarks[pip]) * 1.12


def fingers_up(landmarks):
    if len(landmarks) < 21:
        return {}
    return {
        "index": finger_extended(landmarks, INDEX_TIP, INDEX_PIP),
        "middle": finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP),
        "ring": finger_extended(landmarks, RING_TIP, RING_PIP),
        "pinky": finger_extended(landmarks, PINKY_TIP, PINKY_PIP),
    }


def is_pointing(landmarks):
    up = fingers_up(landmarks)
    return bool(up) and up["index"] and not up["middle"] and not up["ring"]


def is_open_palm(landmarks):
    up = fingers_up(landmarks)
    return bool(up) and all(up.values())


def pinch_of(hand, pixel_threshold=40.0):
    """Use the tracker's size-aware pinch when present, else a pixel distance."""
    if "pinch" in hand:
        return bool(hand["pinch"])
    landmarks = hand.get("landmarks") or []
    if len(landmarks) < 21:
        return False
    return dist(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) < pixel_threshold


def hand_ids(hands):
    """Stable id per hand. Prefer the tracker id; fall back to handedness label."""
    seen = {}
    ids = []
    for hand in hands:
        if hand.get("id"):
            ids.append(str(hand["id"]))
            continue
        label = hand.get("label") or "Hand"
        seen[label] = seen.get(label, 0) + 1
        ids.append(label if seen[label] == 1 else f"{label}-{seen[label]}")
    return ids
