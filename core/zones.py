"""Pitch / goal-mouth zone classification (Opta 0-100 frame, attacking toward x=100)."""
from __future__ import annotations

import numpy as np

SHOT_ZONES = [
    "Six-yard box",
    "Central box",
    "Box – right side",
    "Box – left side",
    "Wide / byline",
    "Edge of box",
    "Long range",
]

GM_ZONES = [
    "High left", "High centre", "High right",
    "Mid left", "Centre", "Mid right",
    "Low left", "Low centre", "Low right",
]

# Opta frame: 16.5 m box = 15.7 units deep, 40.3 m wide = 59.3 units; six-yard = 5.5 m deep, 18.3 m wide
BOX_X = 84.3
SIX_X = 94.8
BOX_Y = (20.4, 79.6)
SIX_Y = (36.5, 63.5)


def shot_zone(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    conds = [
        (x >= SIX_X) & (y >= SIX_Y[0]) & (y <= SIX_Y[1]),
        (x >= BOX_X) & (y >= SIX_Y[0]) & (y <= SIX_Y[1]),
        (x >= BOX_X) & (y < SIX_Y[0]) & (y >= BOX_Y[0]),
        (x >= BOX_X) & (y > SIX_Y[1]) & (y <= BOX_Y[1]),
        (x >= BOX_X),
        (x >= 70),
    ]
    return np.select(conds, SHOT_ZONES[:6], default=SHOT_ZONES[6])


def goalmouth_zone(gy: np.ndarray, gz: np.ndarray) -> np.ndarray:
    """3x3 grid as seen by the shooter. Right of the shooter = lower y (Opta frame)."""
    gy = np.asarray(gy, dtype=float)
    gz = np.asarray(gz, dtype=float)
    h = 34.0 - gy  # + = shooter's right
    horiz = np.where(h < -1.22, "left", np.where(h > 1.22, "right", "centre"))
    vert = np.where(gz < 0.81, "Low", np.where(gz < 1.63, "Mid", "High"))
    out = np.char.add(np.char.add(vert.astype(str), " "), horiz.astype(str))
    out = np.where(out == "Mid centre", "Centre", out)
    out = np.where(np.isnan(gy) | np.isnan(gz), None, out)
    return out
