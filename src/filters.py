"""Smoothing for noisy hand landmarks.

A cheap or dim webcam makes MediaPipe landmarks shake by several pixels per
frame. The One Euro filter removes that shake when the hand is still and
lets fast moves through with little lag, so plucks and sweeps still feel
instant. Reference: Casiez, Roussel and Vogel, CHI 2012.
"""

import math

import numpy as np


def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Vectorised One Euro filter. Works on any numpy array shape."""

    def __init__(self, min_cutoff=1.2, beta=0.02, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x = None
        self._dx = None
        self._t = None

    def reset(self):
        self._x = None
        self._dx = None
        self._t = None

    def __call__(self, value, t):
        value = np.asarray(value, dtype=np.float64)
        if self._x is None or self._x.shape != value.shape:
            self._x = value.copy()
            self._dx = np.zeros_like(value)
            self._t = t
            return value.copy()
        dt = t - self._t
        if dt <= 1e-6:
            dt = 1.0 / 60.0
        self._t = t
        a_d = _alpha(self.d_cutoff, dt)
        dx = (value - self._x) / dt
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        tau = 1.0 / (2.0 * math.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)
        self._x = a * value + (1.0 - a) * self._x
        return self._x.copy()
