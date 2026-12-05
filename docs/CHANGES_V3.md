# v3 changes (Nov 26, 2026)

## Pinch no longer fires by accident
- Measured in 3D: MediaPipe's metric hand model (or stereo millimetres)
  gives the real thumb-to-index distance, so a twisted hand where the thumb
  hides the index on screen is not a pinch.
- The on-screen distance must agree too.
- Separate on/off thresholds (0.30 / 0.45 of palm length).
- Must hold 2 frames to start and 2 frames to end (glitch-proof).
- A new pinch can't start while the palm is edge-on to the camera.
- All tunable in `settings.yaml` -> `gestures`.

## Air Strings
- New strings need BOTH hands pinched at the same time; each pinch is one end.
  A single pinch just shows a hint. (`air.require_two_hands: false` = old way.)
- Pluck with a fingertip as before, or air-press next to a string.
- Remove a string: pinch one end and push it onto the other end ("SNAP!").
  `z` undo and `c` clear still work.

## Camera speed fix
- With DirectShow, MJPG must be requested after the resolution. v2 did it
  before, so the camera ran in YUY2 at about 10 fps. Now 30 fps.
- Default camera is now index 1 (an extra USB camera). Index 0 is usually the
  laptop's own webcam. If the chosen camera is missing, another is used.

## Two-camera 3D (stereo)
- Both cameras captured at once in their own threads, frames paired by
  timestamp, hand model run on both in parallel, matching hands triangulated
  to millimetres.
- On-screen setup: quick (wave a hand) or precise (printed checkerboard).
  Saved to `config/stereo_calibration.yaml`.
- Falls back to one camera automatically: no second camera, not set up, or
  the second camera can't see the hand. One-camera depth is estimated from
  hand size (and auto-matched to stereo when both exist).
- Warns when the cameras no longer line up (bumped or swapped).

## New
- Air press (poke): push a fingertip toward the camera to press. Menu, harp,
  Air Strings. `o` toggles.
- Game 5, Depth Bubbles: bubbles at 3 depths (2 for kids), depth gauge,
  CLOSER/FARTHER hints, learns your reach.
- Game 6, Hologram Lab: 3D hand hologram with orbit camera, floor shadows,
  touchable 3D orbs, red/cyan anaglyph mode, camera picture-in-picture.
- 2 new badges. Printable checkerboard in `docs/`.
- No new packages.
- 75 tests (28 new), including synthetic stereo rigs for triangulation,
  calibration (hands and checkerboard), 3D pinch, poke, depth games.
