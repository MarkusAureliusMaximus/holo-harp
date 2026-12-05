# Two-camera 3D setup

The game works with one camera. A second camera adds real depth in millimetres:
better air presses, Depth Bubbles that know exactly how far you reach, and an
accurate Hologram Lab.

## 1. Mount the cameras

- Put both cameras side by side at the same height, **10 to 20 cm apart**
  (about a hand-width). Wider = better depth, but they must both see your hands.
- Point both at the play area, parallel or turned in slightly.
- **Fix them so they can't move**: clip both on the monitor, or tape them to a
  ruler/board. If either one moves, set up again.
- Stand 50 to 90 cm away. Light from in front of you (lamp or window) helps.

Default indexes in `config/settings.yaml` assume camera 0 is a laptop's built-in
webcam and cameras 1 and 2 are extra USB cameras (for example Logitech C920 and
C922). Change `camera.index` and `stereo.secondary_index` to match your machines.
Run with `--camera2 -1` to turn the second camera off.

## 2. Set up 3D (calibrate)

Start the game (`.\run.ps1`). The menu shows **SET UP 3D**.

**Quick (no printing), about 20 s:** hover/air-press SET UP 3D, or press `s`.
Hold up ONE open hand and move it slowly everywhere: left, right, up, down,
close to the cameras and far away. The bar fills; when it is full you see
how far apart the cameras are. That is it - 3D is on.

**Precise (printed board):** press `S` (shift+s), or start with
`.\run.ps1 --calibrate board`.
1. Print `docs/checkerboard_8x5_25mm.pdf` at **100 % / actual size**.
2. Measure one square. If it is not 25 mm, put the real size in
   `settings.yaml` -> `stereo.square_mm`.
3. Tape it flat to cardboard.
4. Hold it so both cameras see the whole board. It takes a picture by itself
   each time you move or tilt it to a new spot (15 pictures).

The result is saved in `config/stereo_calibration.yaml`. Delete that file (or
press `s` again) to redo it. If the cameras get bumped, the game notices that
the two views no longer line up and asks you to press `s`.

## 3. Play in 3D

| Key | What |
|---|---|
| `5` | Depth Bubbles: pop bubbles at NEAR / MIDDLE / FAR depth |
| `6` | Hologram Lab: your hands as a 3D hologram, touch floating orbs |
| `v` | (Lab) camera angle: orbit, front, side, top |
| `a` | (Lab) red/cyan 3D glasses mode (red lens on the left eye) |
| `o` | air press on/off (push a fingertip toward the camera to press) |
| `p` | debug: FPS, camera sync (skew), 3D accuracy (reproj px), depth |

Air press works in the menu, the harp (press on a string) and Air Strings
(press next to a string).
