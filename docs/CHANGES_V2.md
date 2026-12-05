# v2 changes

## Fixes
- Hands were identified by MediaPipe's Left/Right guess, which flips often.
  A flip swapped the two hands' history and could strum every string at
  once, or drop a string you were holding. Hands now keep an id by position.
- Pinch was a fixed 40 px, so it fired by itself when the hand was far
  from the camera and was hard to reach up close. It is now relative to
  palm size, with hysteresis so it does not flicker.
- No smoothing: landmark shake on a cheap/dim webcam caused false plucks.
  One Euro filter added.
- The window X button only reopened the window. It now quits.
- Missing PortAudio crashed the game instead of running silent.
- Detection confidence 0.7 lost hands on grainy video. Now 0.5.
- Cameras opened in YUY2 at 720p often run at 5-10 fps. MJPG is requested.
- Capture, tracking and drawing ran in one queue; a slow frame built lag.
  A capture thread now always hands over the newest frame.
- Bloom blur ran at full resolution. Now half resolution.
- Particles moved per frame, so effects sped up and slowed with FPS.
- Many overlapping notes could crackle (hard clip, abrupt voice cut). Soft
  clip and voice fade-out added.
- `gestures.py` was unused and removed. NEXT_STEPS.md was out of date.

## New
- Touch-free menu (hover to press) and a hold-to-go-home corner button.
- Kids mode: pentatonic rainbow harp, kid songs, no MISS, bigger text and
  hit zones, gentler bubble game.
- Bubble Pop and Magic Wand games.
- Instrument voices (t), sound effects, jingles.
- 13 badges, high scores, saved locally.
- How-to card when a game opens, "show me your hands" helper, low-light
  warning, FPS/debug overlay (p), fullscreen (w), fingertip comet trails.
- 24 new tests (47 total), no camera or sound card needed.
