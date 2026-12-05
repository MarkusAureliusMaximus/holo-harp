"""Holo Playground: visual music games played with hand tracking.

Games: 1 Holo Harp, 2 Air Strings, 3 Bubble Pop, 4 Magic Wand,
5 Depth Bubbles, 6 Hologram Lab. Kids mode (k) makes everything bigger,
easier and impossible to "lose". Two webcams give real 3D (s = set up).
"""

import argparse
import os
import sys
import time

import cv2
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.air_strings import AirStrings
from src.audio_synth import Synth
from src.bubbles import BubbleGame
from src.calibration import CalibrationWizard
from src.depth_bubbles import DepthBubbleGame
from src.holo_lab import HoloLab
from src.harp import Harp
from src.hologram_renderer import HologramRenderer
from src.menu import DwellMenu, HomeCorner
from src.paint import MagicPaint
from src.progress import ACHIEVEMENTS, Progress

WINDOW = "Holo Playground"
TIMBRES_CYCLE = ["harp", "bell", "marimba", "pad"]

INTROS = {
    "harp": {
        False: ["Sweep a fingertip across the strings", "G = play a song   F = free play"],
        True: ["Swipe your finger across the rainbow!", "Follow the bouncing arrow to play a song"],
    },
    "air": {
        False: ["Pinch with BOTH hands, then pull apart to make a string",
                "Pluck it with a fingertip or an air press. Push its ends together to remove it"],
        True: ["Pinch with both hands and pull them apart!", "Then flick the string with a finger"],
    },
    "bubbles": {
        False: ["Pop bubbles with your index finger", "Gold = bonus   Red X = bomb"],
        True: ["Pop the bubbles with your fingers!", "Every bubble sings a note"],
    },
    "depth": {
        False: ["Bubbles float NEAR, MIDDLE and FAR", "Reach to the right depth to pop them - watch the gauge"],
        True: ["Orange bubbles: reach close!  Blue bubbles: stay back!", "The bar on the right shows how close you are"],
    },
    "lab": {
        False: ["Your hands in 3D. Touch the floating orbs", "v = camera angle   a = red/cyan 3D glasses"],
        True: ["Look, it's your hands in 3D!", "Touch the glowing balls"],
    },
    "paint": {
        False: ["Point one finger to paint light", "Pinch to change color   Two open hands = wipe"],
        True: ["Point your finger like a magic wand!", "Pinch to change colors"],
    },
}


def _play_air(events, synth):
    for event in events:
        kind = event.get("type")
        if kind == "pluck":
            synth.play(event["freq"], event["velocity"])
        elif kind == "sustain":
            synth.sustain(event["key"], event["freq"])
        elif kind == "sustain_off":
            synth.end_sustain(event["key"])
        elif kind == "sustain_off_all":
            synth.end_all_sustains()
    return events


def load_config(path):
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    return loaded or {}


class App:
    """All game state and rules. No camera or window here, so it can be tested with fake hands."""

    def __init__(self, config, synth, progress=None, renderer=None):
        self.config = config
        self.synth = synth
        self.progress = progress or Progress(None)
        self.renderer = renderer or HologramRenderer(config)
        self.harp = Harp(config)
        self.air = AirStrings(config)
        self.bubbles = BubbleGame(config)
        self.paint = MagicPaint(config)
        self.depth = DepthBubbleGame(config)
        self.lab = HoloLab(config)
        self.stereo_status = "single"
        self.calibrate_mode = None
        self.poke_enabled = bool(config.get("depth", {}).get("poke_enabled", True))
        self.menu = DwellMenu(float(config.get("ui", {}).get("dwell_seconds", 1.1)))
        self.home = HomeCorner(float(config.get("ui", {}).get("home_dwell_seconds", 1.4)))
        self.kids = bool(config.get("ui", {}).get("kids_mode", False))
        self.screen = config.get("ui", {}).get("start_screen", "menu")
        self.intro_until = 0.0
        self.last_hands_at = None
        self.started_at = None
        self.debug = False
        self.fps = 0.0
        self.strings_seen = 0
        self.wipes_seen = 0
        self.timbre_i = 0
        self.set_kids(self.kids, 0.0, announce=False)

    # --- screens -------------------------------------------------------------
    def set_kids(self, kids, now, announce=True):
        self.kids = bool(kids)
        for game in (self.harp, self.bubbles, self.paint, self.depth, self.lab):
            game.set_audience(self.kids, now)
        self.relayout_menu()
        self.menu.arm(now)
        if announce:
            self.renderer.toast("Kids mode ON" if self.kids else "Grown-up mode", "", now, (255, 200, 120))
            self.synth.jingle([523.25, 659.25, 783.99] if self.kids else [392.0, 523.25], timbre="bell")

    def relayout_menu(self):
        label = {"uncalibrated": "SET UP 3D", "on": "3D ON - REDO SETUP"}.get(self.stereo_status)
        self.menu.layout_main(self.kids, label)

    def set_stereo_status(self, status):
        if status != self.stereo_status:
            self.stereo_status = status
            self.relayout_menu()

    def go(self, screen, now):
        self.synth.end_all_sustains()
        self.renderer.clear()
        self.progress.save()
        self.screen = screen
        self.intro_until = now + (5.0 if self.kids else 3.5)
        self.home.arm(now)
        self.menu.arm(now)
        if screen == "bubbles":
            self.bubbles.reset(now)
        elif screen == "depth":
            self.depth.reset(now)
        elif screen == "lab":
            self.lab.reset(now)
        elif screen == "calibrate" and self.calibrate_mode is None:
            self.calibrate_mode = "hands"
        if screen != "calibrate":
            self.calibrate_mode = None

    # --- frame ---------------------------------------------------------------
    def step(self, frame_size, hands, now, dt=None):
        width, height = frame_size
        if self.started_at is None:
            self.started_at = now
        visible = [h for h in hands if not h.get("predicted")]
        if visible:
            self.last_hands_at = now
        badges = self.progress.hands_seen(len(visible))

        events = []
        if self.screen == "menu":
            chosen = self.menu.update(hands, width, height, now)
            if chosen == "toggle_kids":
                self.set_kids(not self.kids, now)
            elif chosen == "calibrate":
                self.calibrate_mode = "hands"
                self.go("calibrate", now)
                return {"instrument": "calibrate", "kids": self.kids}
            elif chosen:
                self.synth.jingle([523.25, 783.99], step=0.07, timbre="bell")
                self.go(chosen, now)
            scene = {
                "instrument": "menu",
                "kids": self.kids,
                "title": "HOLO PLAYGROUND",
                "buttons": self.menu.view(),
                "badges": (len(self.progress.data["badges"]), len(ACHIEVEMENTS)),
            }
        elif self.screen == "calibrate":
            return {"instrument": "calibrate", "kids": self.kids}
        else:
            if self.home.update(hands, width, height, now):
                self.go("menu", now)
                return self.step(frame_size, hands, now, dt)
            events, scene, more = self._game_step(hands, width, height, now, dt)
            badges += more
            scene["home_progress"] = self.home.progress
            if now < self.intro_until:
                remain = self.intro_until - now
                scene["intro"] = (INTROS[self.screen][self.kids], min(1.0, remain / 0.6))

        for badge in badges:
            self.renderer.toast(badge["title"], badge["desc"], now, badge=True)
            self.synth.jingle([523.25, 659.25, 783.99, 1046.5], timbre="bell", velocity=0.5)

        self.renderer.update(events, dt)
        scene["kids"] = self.kids
        scene["volume"] = self.synth.volume
        scene["audio"] = self.synth.ready
        no_hands_for = now - (self.last_hands_at if self.last_hands_at is not None else self.started_at)
        scene["no_hands"] = no_hands_for > 2.5
        return scene

    def _game_step(self, hands, width, height, now, dt=None):
        synth = self.synth
        badges = []
        if self.screen == "harp":
            events = self.harp.update(hands, width, height, now)
            for e in events:
                synth.play(e["freq"], e["velocity"])
            if events:
                badges += self.progress.note_played(len(events))
                badges += self.progress.harp_combo(self.harp.combo)
            if self.harp.last_clear:
                badges += self.progress.song_cleared(self.harp.last_clear)
                synth.jingle([523.25, 659.25, 783.99, 1046.5, 1318.5], step=0.08, timbre="bell")
                self.renderer.update([{"type": "pop", "pos": (width // 2, height // 2), "color": (60, 215, 255),
                                       "size": 120, "gold": True}])
                self.harp.last_clear = None
            scene = self.harp.view()
        elif self.screen == "air":
            events = _play_air(self.air.update(hands, now), synth)
            plucks = [e for e in events if e.get("type") == "pluck"]
            if plucks:
                badges += self.progress.note_played(len(plucks))
            if len(self.air.strings) != self.strings_seen:
                self.strings_seen = len(self.air.strings)
                badges += self.progress.strings_made(self.strings_seen)
            scene = self.air.view()
        elif self.screen == "bubbles":
            events = self.bubbles.update(hands, width, height, now)
            for e in events:
                kind = e["type"]
                if kind == "pop":
                    synth.play(e["freq"], 0.7, timbre="marimba" if not e.get("gold") else "bell")
                    synth.sfx("pop", 700.0)
                    badges += self.progress.note_played(1)
                    badges += self.progress.bubble_popped(e.get("combo", 0), e.get("gold", False))
                elif kind == "boom":
                    synth.sfx("boom")
                elif kind == "start":
                    synth.jingle([392.0, 523.25, 659.25], step=0.08, timbre="bell")
                elif kind == "round_over":
                    key = "bubbles_kids" if self.kids else "bubbles"
                    more, new_high = self.progress.bubble_round(key, e["score"], e["popped"])
                    badges += more
                    if new_high and e["score"] > 0 and not self.kids:
                        self.renderer.toast("NEW HIGH SCORE!", f"{e['score']} points", now, (120, 255, 160))
                    synth.jingle([783.99, 659.25, 523.25, 659.25, 1046.5], step=0.1, timbre="bell")
                    self.progress.save()
            scene = self.bubbles.view(now)
            scene["high"] = self.progress.high_score("bubbles_kids" if self.kids else "bubbles")
        elif self.screen == "depth":
            events = self.depth.update(hands, width, height, now)
            for e in events:
                kind = e["type"]
                if kind == "pop":
                    synth.play(e["freq"], 0.7, timbre="marimba" if not e.get("gold") else "bell")
                    synth.sfx("pop", 700.0)
                    badges += self.progress.note_played(1)
                    badges += self.progress.depth_popped(self.depth.popped)
                elif kind == "boom":
                    synth.sfx("boom")
                elif kind == "start":
                    synth.jingle([392.0, 523.25, 659.25], step=0.08, timbre="bell")
                elif kind == "round_over":
                    key = "depth_kids" if self.kids else "depth"
                    more, new_high = self.progress.bubble_round(key, e["score"], 0)
                    badges += more
                    if new_high and e["score"] > 0 and not self.kids:
                        self.renderer.toast("NEW HIGH SCORE!", f"{e['score']} points", now, (120, 255, 160))
                    synth.jingle([783.99, 659.25, 523.25, 659.25, 1046.5], step=0.1, timbre="bell")
                    self.progress.save()
            scene = self.depth.view(now)
            scene["high"] = self.progress.high_score("depth_kids" if self.kids else "depth")
        elif self.screen == "lab":
            raw_events = self.lab.update(hands, now, dt or 1 / 30.0)
            events = []
            if raw_events:
                project, _f = self.lab.camera.projector(width, height)
            for e in raw_events:
                synth.play(e["freq"], 0.8, timbre="bell")
                badges += self.progress.note_played(1)
                badges += self.progress.orb_touched(self.lab.touched)
                uv, _z = project(e.get("pos3d", self.lab.centre))
                events.append({"type": "pop", "pos": (int(uv[0][0]), int(uv[0][1])), "color": e["color"],
                               "size": 50, "name": ""})
            scene = self.lab.view(now)
        else:  # paint
            events = self.paint.update(hands, width, height, now)
            for e in events:
                if e["type"] == "note":
                    synth.play(e["freq"], e["velocity"], timbre="bell" if self.kids else "pad")
                elif e["type"] == "pop":
                    synth.sfx("pop", 900.0)
                elif e["type"] == "whoosh":
                    synth.sfx("whoosh")
                    self.wipes_seen += 1
                    badges += self.progress.wiped()
            badges += self.progress.painted(self.paint.points_drawn)
            events = [e for e in events if e["type"] != "note"]
            scene = self.paint.view(now)
        return events, scene, badges

    # --- keys ----------------------------------------------------------------
    def key(self, key, now):
        """Returns False when the app should quit."""
        if key in (ord("q"), 27):
            return False
        screens = {ord("1"): "harp", ord("2"): "air", ord("3"): "bubbles", ord("4"): "paint",
                   ord("5"): "depth", ord("6"): "lab"}
        if key in screens:
            self.go(screens[key], now)
        elif key in (ord("m"), ord("0"), 9):
            self.go("menu", now)
        elif key == ord("k"):
            self.set_kids(not self.kids, now)
        elif key in (ord("s"), ord("S")):
            if self.stereo_status == "single":
                self.renderer.toast("3D setup needs a second camera", "set stereo.secondary_index in settings.yaml",
                                    now, (80, 120, 255))
            else:
                self.calibrate_mode = "board" if key == ord("S") else "hands"
                self.go("calibrate", now)
        elif key == ord("o"):
            self.poke_enabled = not self.poke_enabled
            self.renderer.toast("Air press " + ("ON" if self.poke_enabled else "OFF"),
                                "push a fingertip toward the camera to press", now, (255, 200, 120))
        elif key == ord("v") and self.screen == "lab":
            name = self.lab.camera.cycle()
            self.renderer.toast("View: " + name.upper(), "", now, (255, 200, 120))
        elif key == ord("a") and self.screen == "lab":
            self.lab.anaglyph = not self.lab.anaglyph
            self.renderer.toast("Red/cyan 3D " + ("ON" if self.lab.anaglyph else "OFF"),
                                "red lens on the LEFT eye", now, (255, 200, 120))
        elif key == ord("p"):
            self.debug = not self.debug
        elif key == ord("t"):
            self.timbre_i = (self.timbre_i + 1) % len(TIMBRES_CYCLE)
            self.synth.set_timbre(TIMBRES_CYCLE[self.timbre_i])
            self.renderer.toast("Sound: " + TIMBRES_CYCLE[self.timbre_i].upper(), "", now, (255, 200, 120))
            self.synth.play(523.25, 0.7)
        elif key in (ord("-"), ord("_")):
            self.synth.set_volume(self.synth.volume - 0.05)
        elif key in (ord("="), ord("+")):
            self.synth.set_volume(self.synth.volume + 0.05)
        elif key == ord("c"):
            self.renderer.clear()
            if self.screen == "harp":
                self.harp.reset(now)
            elif self.screen == "air":
                _play_air(self.air.clear(now), self.synth)
            elif self.screen == "paint":
                self.paint.clear(now)
                self.synth.sfx("whoosh")
        elif key == ord("z") and self.screen == "air":
            _play_air(self.air.undo(now), self.synth)
        elif key == ord("f") and self.screen == "harp":
            self.harp.free_play(now)
        elif key == ord("g"):
            if self.screen == "harp":
                self.harp.challenge(now)
            elif self.screen == "bubbles":
                self.bubbles.start(now)
            elif self.screen == "depth":
                self.depth.start(now)
        return True


def main():
    parser = argparse.ArgumentParser(description="Holo Playground hand-tracking music games")
    parser.add_argument("--camera", type=int, default=None, help="Camera index")
    parser.add_argument("--config", type=str, default="config/settings.yaml")
    parser.add_argument("--no-audio", action="store_true", help="Run with visuals only")
    parser.add_argument("--kids", action="store_true", help="Start in kids mode")
    parser.add_argument("--game", choices=["menu", "harp", "air", "bubbles", "paint", "depth", "lab"], default=None)
    parser.add_argument("--camera2", type=int, default=None, help="Second camera index for 3D (-1 = off)")
    parser.add_argument("--calibrate", choices=["hands", "board"], default=None, help="Open the 3D setup")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--kinect", action="store_true", help="Kept for compatibility. Kinect is not enabled.")
    args = parser.parse_args()

    if args.kinect:
        print("Kinect mode is not installed. Using the webcam. See docs/kinect_setup.md.")

    from src.hand_tracker import HandTracker

    config = load_config(args.config)
    ui = config.setdefault("ui", {})
    if args.kids:
        ui["kids_mode"] = True
    if args.game:
        ui["start_screen"] = args.game
    camera_id = args.camera if args.camera is not None else config.get("camera", {}).get("index", 0)
    if args.camera2 is not None:
        config.setdefault("stereo", {})["secondary_index"] = None if args.camera2 < 0 else args.camera2

    audio_cfg = config.get("audio", {})
    tracker = HandTracker(camera_id=camera_id, config=config)
    synth = Synth(
        volume=float(audio_cfg.get("volume", 0.35)),
        enabled=bool(audio_cfg.get("enabled", True)) and not args.no_audio,
    )
    save_path = os.path.join(ROOT, config.get("progress", {}).get("file", "saves/progress.json"))
    progress = Progress(save_path)
    app = App(config, synth, progress)

    print("Holo Playground")
    print(f"Camera {tracker.camera_index}: {tracker.camera_size[0]}x{tracker.camera_size[1]}")
    if tracker.has_second_camera:
        print(f"Second camera {tracker.camera2_index}: 3D {tracker.stereo_state}"
              + ("" if tracker.calibration else " - press s for the 3D setup"))
    elif tracker.stereo_error:
        print("3D off: " + tracker.stereo_error)
    print("1 harp  2 air strings  3 bubble pop  4 magic wand  5 depth bubbles  6 hologram lab")
    print("m menu  k kids  s 3D setup  o air press  t sound  p fps  w fullscreen  -/= volume  q quit")
    app.set_stereo_status(tracker.stereo_state)
    if args.calibrate and tracker.has_second_camera:
        app.calibrate_mode = args.calibrate
        app.go("calibrate", time.monotonic())
    print("Audio is local. Nothing is recorded." if synth.ready else f"Audio off ({synth.error}).")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    fullscreen = args.fullscreen or bool(ui.get("fullscreen", False))
    if fullscreen:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    last = time.monotonic()
    misses = 0
    wizard = None
    try:
        while True:
            frame, hands = tracker.get_frame()
            if frame is None:
                misses += 1
                if misses > 10 or tracker.camera_failing:
                    print("Camera stopped sending frames.")
                    break
                continue
            misses = 0
            now = time.monotonic()
            dt = now - last
            last = now
            app.fps = 0.9 * app.fps + 0.1 * (1.0 / max(dt, 1e-3))

            tracker.pipeline.poke_enabled = app.poke_enabled
            app.set_stereo_status(tracker.stereo_state)

            if app.screen == "calibrate":
                if wizard is None or wizard.mode != app.calibrate_mode:
                    wizard = CalibrationWizard(app.calibrate_mode or "hands", config)
                    tracker.process_secondary = True
                state = wizard.update(tracker.raw, now)
                if state == "done" and wizard.result is not None and wizard.finished_at == now:
                    tracker.set_calibration(wizard.result)
                    app.set_stereo_status(tracker.stereo_state)
                    app.synth.jingle([523.25, 659.25, 783.99, 1046.5], timbre="bell")
                if state in ("done",) and now - wizard.finished_at > 4.0:
                    app.go("menu", now)
                output = wizard.render(tracker.raw, frame.shape[1], frame.shape[0], now)
                cv2.imshow(WINDOW, output)
                key = cv2.waitKey(1) & 0xFF
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (27, ord("m")):
                    app.go("menu", now)
                elif key in (ord("s"), ord("S")):
                    app.calibrate_mode = "board" if key == ord("S") else "hands"
                    wizard = None
                elif key == ord("q"):
                    break
                continue
            if wizard is not None:
                wizard = None
                tracker.process_secondary = False

            scene = app.step((frame.shape[1], frame.shape[0]), hands, now, dt)
            if app.screen == "calibrate":
                continue
            info = tracker.light_info
            state = tracker.stereo_state
            if state == "on":
                scene["depth_status"] = f"3D: two cameras ({tracker.stats.get('stereo_hands', 0)} hands)"
            elif state == "uncalibrated":
                scene["depth_status"] = "3D: 2nd camera ready - press s to set up"
            else:
                scene["depth_status"] = "3D: one-camera estimate"
            if tracker.stereo_error:
                scene["depth_status"] = tracker.stereo_error
            scene["poke_on"] = app.poke_enabled
            if info.get("too_dark"):
                scene["light"] = "Too dark - turn on a light"
            elif info.get("boosted"):
                scene["light"] = "Low light: auto-boost on"
            if app.debug:
                scene["debug"] = {
                    "fps": f"{app.fps:.0f}",
                    "cam": f"{frame.shape[1]}x{frame.shape[0]}",
                    "hands": len(hands),
                    "light": f"{info.get('brightness', 0):.0f}",
                    "gamma": f"{info.get('gamma', 1):.2f}",
                    "3d": tracker.stereo_state,
                    "skew ms": tracker.stats.get("skew_ms"),
                    "reproj px": tracker.stats.get("reproj_px"),
                    "depth mm": next((f"{h['depth']:.0f}" for h in hands if h.get("depth")), "-"),
                }
            output = app.renderer.render(frame, scene, hands, now)
            cv2.imshow(WINDOW, output)

            key = cv2.waitKey(1) & 0xFF
            # Closing the window with the X button ends the game.
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 255:
                continue
            if key == ord("w"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif not app.key(key, now):
                break
    finally:
        progress.save()
        tracker.release()
        synth.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
