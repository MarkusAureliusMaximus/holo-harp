# Holo Harp (Holo Playground v3)

A holographic gesture UI and set of hand-tracking music games for kids and
grown-ups. A webcam tracks both hands on this computer. The picture and the
sound stay on this machine. Frames are not saved and are not uploaded.

This repository is the v3 source (Python 3.12, OpenCV, MediaPipe). The on-disk
hand model is included so the app does not download anything at runtime.

## Features

- **Holo Harp** — an 8-string C major harp, plus a song challenge with score
  and combo. Kids mode uses 6 rainbow pentatonic strings, easy songs, and a
  bouncing arrow (no MISS).
- **Air Strings** — pinch with both hands and pull apart to make a string,
  then pluck it with a fingertip or an air press.
- **Bubble Pop** — timed rounds of musical bubbles, with a gentler kids mode.
- **Magic Wand** — point to paint light that sings; pinch to change color.
- **Depth Bubbles** and **Hologram Lab** — reach in depth and see your hands
  as a 3D hologram (better with two cameras).
- Dwell-based menu: no keyboard is required to play. Hold a fingertip over a
  button (or the home icon) to select it.
- Optional two-camera stereo for real depth in millimetres. See
  `docs/STEREO_SETUP.md`.
- 15 badges and high scores, saved locally in `saves/progress.json`.
- 75 automated tests, most of them synthetic (no webcam required).

## Screenshots

These are real captures of the app. None were generated or edited for this
README.

v3 shots (from the `hgui-shots/v3/` set) include the two-camera **Set up 3D**
control, Hologram Lab, and Depth Bubbles:

![v3 menu with Set up 3D](docs/screenshots/v3/m_menu.jpg)

![Hologram Lab](docs/screenshots/v3/m_lab.jpg)

![v3 games contact sheet](docs/screenshots/v3/contact.jpg)

The numbered shots in `docs/screenshots/` came from the same `hgui-shots`
folder (not the `v3/` subfolder). They show the 6-game menu and games. The
**Set up 3D** button is missing on some menus because that control only
appears when two cameras are present. `contact.jpg` is a montage that also
includes older v2 tiles (a 4-game menu and "badges 0/13").

![Menu, no hands](docs/screenshots/00_menu_nohands.png)

![Holo Harp free play](docs/screenshots/02_harp_free.png)

![Kids harp (Mary's Lamb)](docs/screenshots/04_kids_harp.png)

![Kids mode menu](docs/screenshots/10_menu_kids.png)

## Requirements

- **Python 3.12** (see the warning below about 3.14).
- A webcam. A second webcam is optional and unlocks real 3D.
- The packages in `requirements.txt`.
- On Linux, PortAudio (`libportaudio2` on Debian/Ubuntu) so `sounddevice` can
  play tones. Windows users typically get this via the package wheel.
- The hand model at `models/hand_landmarker.task` (about 7.5 MB). Origin and
  SHA-256 are in `models/SOURCE.txt`. The official file is
  `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
  if you ever need to re-download it and check the hash.

Install with `--no-deps`. MediaPipe 0.10.21 also declares jax, jaxlib, and
sentencepiece. Those are for its LLM bundler. This game does not import them.

MediaPipe is pinned at 0.10.21. The 0.10.35 wheel contains a Clearcut uploader
for `https://play.googleapis.com/log` and has no off switch. Use
`opencv-contrib-python` only. Do not also install `opencv-python`.

Do not build this environment with Python 3.14. The only MediaPipe build for
3.14 is 0.10.35. `tests/test_model.py` fails if a later install puts the
uploader back.

## Setup and run (`run.ps1`)

On Windows, from the project folder:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-deps -r requirements.txt
.\run.ps1
```

`run.ps1` launches `.venv\Scripts\python.exe -m src.main`. Useful flags:

```powershell
.\run.ps1                 # opens the menu
.\run.ps1 --kids          # start in kids mode
.\run.ps1 --game lab      # jump straight into a game (harp, air, bubbles, paint, depth, lab)
.\run.ps1 --calibrate hands   # open the two-camera 3D setup (or: board)
.\run.ps1 --camera2 -1    # ignore the second camera
.\run.ps1 --fullscreen
.\run.ps1 --camera 0      # built-in webcam (default in settings.yaml is 1, an extra USB camera)
```

On Linux or macOS, after creating a Python 3.12 venv and installing the same
requirements:

```bash
python -m venv .venv
.venv/bin/python -m pip install --no-deps -r requirements.txt
.venv/bin/python -m src.main
```

Default camera indexes assume a laptop webcam at 0 and extra USB cameras at 1
and 2. Pass `--camera` / `--camera2` if yours differ.

## Tests

The suite is 75 tests. They use synthetic hands and cameras; they do not open
a live webcam. From the project folder:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

```bash
.venv/bin/python -m unittest discover -s tests -v
```

`tests/test_model.py` loads the local MediaPipe model on a blank frame (still
no camera). Audio tests need a working PortAudio install, as above.

## No keyboard needed

Hold a fingertip over a menu button and watch it fill up. In every game, hold
a fingertip over the little house (top left) to go back to the menu.

## Games

| Key | Game | Grown-ups | Kids mode |
|---|---|---|---|
| 1 | **Holo Harp** | 8-string C major harp. `g` song challenge with score and combo, `f` free play | 6 rainbow strings (pentatonic, every swipe sounds nice), easy songs, bouncing arrow, no MISS |
| 2 | **Air Strings** | Pinch with BOTH hands and pull apart to make a string. Pinch an end to stretch it, push it onto the other end to remove it. Pluck with a fingertip or air press | same |
| 3 | **Bubble Pop** | 60 s rounds, index finger only, gold = bonus, red X = bomb, combo, high score | 90 s, big slow bubbles, any fingertip pops, no bombs, note letters on bubbles |
| 4 | **Magic Wand** | Point one finger to paint light that sings. Pinch = next color. Two open palms = wipe | same, trails fade faster |
| 5 | **Depth Bubbles** | Bubbles at NEAR / MIDDLE / FAR; reach to the right depth | 2 depths, wide margin |
| 6 | **Hologram Lab** | Your hands as a spinning 3D hologram; touch floating orbs. `v` view, `a` red/cyan 3D | bigger orbs |

## Keys

`m` menu, `1`-`6` games, `k` kids mode, `s` quick 3D setup, `S` checkerboard 3D setup,
`o` air press on/off, `v`/`a` Hologram Lab view / red-cyan 3D, `t` change sound (harp, bell,
marimba, pad), `-`/`=` volume, `c` clear/reset, `z` undo air string,
`g` song / restart round, `f` free play, `p` FPS and camera info,
`w` fullscreen, `q` quit. The window X button also quits.

## Two cameras = real 3D

See `docs/STEREO_SETUP.md`. Short version: mount both cameras side by side
10-20 cm apart, start the game, press `s`, wave one open hand around for
20 seconds. Push a fingertip toward the camera ("air press") to press things.

## Webcam tips

- Face a lamp or window. Light from behind you makes hands hard to see.
- Stand about an arm's length from the camera so both hands fit.
- A plain background helps.
- Press `p` to see FPS, camera size and light level.

v2 already copes with weak webcams: it asks for MJPG (30 fps at 720p on
most USB cams), brightens dark frames and boosts flat ones before tracking,
runs the hand model on a 640-px copy, smooths shaky landmarks, keeps a hand
alive through short dropouts, gives each hand a stable id, and measures the
pinch against palm size so it works near and far. All of these live in
`config/settings.yaml`.

Challenge songs are public-domain melodies. The game synthesizes all tones. It
does not ship recordings.

Kinect v2 is documented in `docs/kinect_setup.md` and is not installed.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Markus Peterson.
