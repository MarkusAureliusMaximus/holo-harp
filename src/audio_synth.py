"""Local note synth. Sound stays on this machine. Nothing is recorded or uploaded.

v2 adds instrument voices (harp, bell, marimba, soft pad), short sound effects
(pop, boom, whoosh), delayed notes for little jingles, and a soft voice
limit so stolen notes fade instead of clicking.
"""

import threading

import numpy as np

try:
    import sounddevice as sd
except (ImportError, OSError):  # OSError: PortAudio missing
    sd = None

# partial ratio, partial level, decay rate (per second), note length (s)
TIMBRES = {
    "harp": {"partials": ((1.0, 0.72), (2.0, 0.20), (3.0, 0.08)), "decay": 5.5, "dur": 0.62, "attack": 0.012},
    "bell": {"partials": ((1.0, 0.6), (2.76, 0.25), (5.40, 0.12), (8.93, 0.05)), "decay": 3.0, "dur": 1.1, "attack": 0.004},
    "marimba": {"partials": ((1.0, 0.8), (4.0, 0.15), (9.2, 0.05)), "decay": 9.0, "dur": 0.45, "attack": 0.003},
    "pad": {"partials": ((1.0, 0.6), (2.0, 0.25), (3.0, 0.1), (1.005, 0.3)), "decay": 1.6, "dur": 1.2, "attack": 0.08},
    "pop": {"partials": ((1.0, 0.9), (2.0, 0.1)), "decay": 22.0, "dur": 0.16, "attack": 0.002, "glide": 2.2},
    "boom": {"partials": ((1.0, 0.8), (1.5, 0.3), (2.3, 0.2)), "decay": 6.0, "dur": 0.6, "attack": 0.002, "glide": 0.35, "noise": 0.35},
    "whoosh": {"partials": (), "decay": 4.0, "dur": 0.35, "attack": 0.08, "noise": 0.5},
}

MAX_VOICES = 24


class Synth:
    def __init__(self, volume=0.35, enabled=True, sample_rate=44100):
        self.sample_rate = sample_rate
        self.volume = float(min(0.8, max(0.0, volume)))
        self.timbre = "harp"
        self._voices = []
        self._sustains = {}
        self._lock = threading.Lock()
        self._stream = None
        self._rng = np.random.default_rng(7)
        self.ready = False
        self.error = ""
        if not enabled:
            self.error = "disabled"
            return
        if sd is None:
            self.error = "sounddevice is not installed"
            return
        try:
            self._stream = sd.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                blocksize=512,
                callback=self._callback,
            )
            self._stream.start()
            self.ready = True
        except Exception as exc:
            self.error = str(exc)
            self._stream = None

    def set_volume(self, volume):
        self.volume = float(min(0.8, max(0.0, volume)))

    def set_timbre(self, name):
        if name in TIMBRES:
            self.timbre = name

    def make_voice(self, freq, velocity=0.8, timbre=None, delay=0.0):
        spec = TIMBRES.get(timbre or self.timbre, TIMBRES["harp"])
        return {
            "freq": float(freq),
            "vel": float(min(1.0, max(0.15, velocity))),
            "pos": -int(max(0.0, delay) * self.sample_rate),
            "dur": int(spec["dur"] * self.sample_rate),
            "attack": max(1, int(spec["attack"] * self.sample_rate)),
            "spec": spec,
            "phase": np.zeros(max(1, len(spec["partials"]))),
            "fade": None,
        }

    def play(self, freq, velocity=0.8, timbre=None, delay=0.0):
        if not self.ready:
            return
        voice = self.make_voice(freq, velocity, timbre, delay)
        with self._lock:
            self._voices.append(voice)
            # Fade the oldest voices out instead of cutting them.
            excess = len([v for v in self._voices if v["fade"] is None]) - MAX_VOICES
            for old in self._voices:
                if excess <= 0:
                    break
                if old["fade"] is None:
                    old["fade"] = int(0.03 * self.sample_rate)
                    excess -= 1

    def jingle(self, freqs, step=0.09, timbre="bell", velocity=0.6):
        for i, freq in enumerate(freqs):
            self.play(freq, velocity, timbre=timbre, delay=i * step)

    def sfx(self, name, freq=None):
        defaults = {"pop": 520.0, "boom": 90.0, "whoosh": 300.0}
        self.play(freq or defaults.get(name, 440.0), 0.7, timbre=name)

    def sustain(self, key, freq, velocity=0.22):
        """Hold a tone and glide its pitch. Used while a string is stretched."""
        if not self.ready:
            return
        freq = float(freq)
        with self._lock:
            voice = self._sustains.get(key)
            if voice and voice["release"] is None:
                voice["freq"] = freq
                return
            if len(self._sustains) >= 4:
                return
            self._sustains[key] = {
                "freq": freq,
                "vel": float(min(0.4, max(0.08, velocity))),
                "phase": 0.0,
                "age": 0,
                "release": None,
            }

    def end_sustain(self, key):
        with self._lock:
            voice = self._sustains.get(key)
            if voice and voice["release"] is None:
                voice["release"] = int(0.16 * self.sample_rate)

    def end_all_sustains(self):
        release_samples = int(0.16 * self.sample_rate)
        with self._lock:
            for voice in self._sustains.values():
                if voice["release"] is None:
                    voice["release"] = release_samples

    def close(self):
        stream = self._stream
        self._stream = None
        self.ready = False
        if stream is not None:
            stream.stop()
            stream.close()

    def render_block(self, frames):
        """Mix one block. Public so tests can check the output without a sound card."""
        buffer = np.zeros(frames, dtype=np.float32)
        with self._lock:
            self._mix_sustains(buffer, frames)
            keep = []
            for voice in self._voices:
                if self._mix_voice(buffer, voice, frames):
                    keep.append(voice)
            self._voices = keep
        buffer *= self.volume
        # Soft clip keeps chords from crackling.
        np.tanh(buffer * 1.2, out=buffer)
        return buffer

    def _callback(self, outdata, frames, time_info, status):
        outdata[:, 0] = self.render_block(frames)

    def _mix_voice(self, buffer, voice, frames):
        start = voice["pos"]
        voice["pos"] = start + frames
        if voice["pos"] <= 0:
            return True  # still waiting for its delay
        spec = voice["spec"]
        samples = start + np.arange(frames, dtype=np.float64)
        active = samples >= 0
        t = np.maximum(samples, 0) / self.sample_rate
        attack = np.minimum(1.0, np.maximum(samples, 0) / voice["attack"])
        envelope = attack * np.exp(-spec["decay"] * t)
        envelope[samples >= voice["dur"]] = 0.0
        envelope[~active] = 0.0
        if voice["fade"] is not None:
            remain = voice["fade"]
            fade = np.clip((remain - np.arange(frames)) / max(remain, 1), 0.0, 1.0)
            envelope *= fade
            voice["fade"] = remain - frames
        freq = voice["freq"]
        glide = spec.get("glide")
        if glide:
            # Exponential pitch slide over the note length.
            ratio = glide ** (t / max(1e-3, voice["dur"] / self.sample_rate))
            inst_freq = freq * ratio
        else:
            inst_freq = np.full(frames, freq)
        wave = np.zeros(frames)
        for i, (mult, level) in enumerate(spec["partials"]):
            inc = 2.0 * np.pi * inst_freq * mult / self.sample_rate
            phases = voice["phase"][i] + np.cumsum(inc * active)
            wave += level * np.sin(phases)
            voice["phase"][i] = phases[-1] % (2.0 * np.pi)
        noise = spec.get("noise")
        if noise:
            wave += noise * self._rng.uniform(-1.0, 1.0, frames)
        buffer += (wave * envelope * voice["vel"]).astype(np.float32)
        if voice["fade"] is not None and voice["fade"] <= 0:
            return False
        return voice["pos"] < voice["dur"]

    def _mix_sustains(self, buffer, frames):
        attack_len = max(1, int(0.03 * self.sample_rate))
        finished = []
        samples = np.arange(frames, dtype=np.float32)
        for key, voice in self._sustains.items():
            increment = 2.0 * np.pi * voice["freq"] / self.sample_rate
            phases = voice["phase"] + increment * samples
            wave = (
                0.72 * np.sin(phases)
                + 0.20 * np.sin(2.0 * phases)
                + 0.08 * np.sin(3.0 * phases)
            )
            attack = np.minimum(1.0, (voice["age"] + samples) / attack_len)
            if voice["release"] is None:
                envelope = attack
                voice["age"] += frames
            else:
                remaining = voice["release"]
                fade = np.clip((remaining - samples) / max(remaining, 1), 0.0, 1.0)
                envelope = attack * fade
                voice["release"] = remaining - frames
                voice["age"] += frames
                if voice["release"] <= 0:
                    finished.append(key)
            voice["phase"] = float((voice["phase"] + increment * frames) % (2.0 * np.pi))
            buffer += wave * envelope * voice["vel"]
        for key in finished:
            self._sustains.pop(key, None)
