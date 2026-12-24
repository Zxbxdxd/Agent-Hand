"""Simulation-only preload reserve on already opposed edge contacts.

Use measured pressure at 50 Hz. Coordinate the thumb and previously loaded
fingers without a reset at the next step. The previous command is considered
only when the target, binding, both live grips and all six commands on each
hand still match. Nothing here estimates force on a physical device.
"""

import numpy as np

from .paired_load import update as checked_readings


def reserve(first, actual, current):
    # Validate shape, finiteness and sign using the same channel schema.
    checked_readings(first, actual, current)
    first, actual, current = (np.asarray(x, float) for x in (first, actual, current))
    active = first >= 0.1
    if (current < -0.055 - 1.0e-9).any() or (current > 0.085 + 1.0e-9).any():
        raise ValueError("preload outside original bounds")
    target = np.where(active, np.maximum(first, [6.0, 2.2, 2.2, 2.2, 2.2]), 0.0)
    # Retain a small positive reserve through a short reversal of arm load.
    # At large loads progressively let the controller back off toward the
    # original opening limit, still with the same motor slew and absolute cap.
    floor = np.array([0.031, 0.03, 0.03, 0.03, 0.03])
    relief = np.maximum(0.0, actual - np.array([11.0, 5.0, 5.0, 5.0, 5.0]))
    floor = np.maximum(-0.055, floor - 0.012 * relief)
    rate = 0.005 * (target - actual) - 0.012 * current
    desire = np.clip(current + rate, floor, 0.085)
    result = current + np.clip(desire - current, -0.009, 0.009)
    return np.where(active, result, 0.0), target


def snapshot(anchor, body, commands, binding):
    prev = anchor.get("backrest") or {}
    if not (
        anchor.get("side") == "both"
        and anchor.get("native_five")
        and not anchor.get("halted")
        and prev.get("body") == body
        and binding is not None
        and prev.get("grip_id") == binding
        and prev.get("uses_preload_reserve")
        and "last_sent" in prev
        and "initial" in prev
        and "bias" in prev
        and "avg" in prev
        and "joints" in prev
    ):
        return None
    q = np.asarray(commands, float)
    if (
        q.shape != (2, 6)
        or not np.isfinite(q).all()
        or not np.array_equal(q, prev["last_sent"])
    ):
        return None
    return {
        "joints": [np.array(j, copy=True) for j in prev["joints"]],
        "initial": prev["initial"].copy(),
        "avg": prev["avg"].copy(),
        "bias": prev["bias"].copy(),
        "uses_preload_reserve": True,
        "last_sent": q.copy(),
        "preserved_origin": True,
        "grip_id": binding,
    }
