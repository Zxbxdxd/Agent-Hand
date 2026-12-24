"""Translate two loaded wrists together, independent of lateral weight transfer.

This adapter handles level, straight, stopping five-point translations only.
Keep other motions on the common stack. The two-arm work here uses the public
command and robot state only; the simulation-side contact sensor checks the
original opposed grasp and regulates preload separately.
"""

import math

import numpy as np


def applicable(anchor, yaw, target_yaw, delta, *, opposed):
    if (
        anchor.get("side") != "both"
        or not anchor.get("native_five")
        or "backrest" not in anchor
        or anchor.get("halted")
        or not opposed
        or any(k in anchor for k in ("load_path", "load_torque", "terminal", "unload"))
    ):
        return False
    v = np.asarray(delta, float)
    if (
        v.shape != (2,)
        or not np.isfinite(v).all()
        or not np.isfinite([yaw, target_yaw]).all()
    ):
        return False
    reach = float(np.linalg.norm(v))
    return bool(
        abs(math.remainder(target_yaw - yaw, math.tau)) < 1e-9
        and 0.02 <= reach <= 0.22 + 1e-6
        and v @ [math.cos(yaw), math.sin(yaw)] >= 0.8 * reach
    )


def offset(delta, u):
    """Same cubic and exact five knots as the rigid template. Zero speed at both ends."""
    t = min(1.0, max(0.0, u / 0.8))
    return (t * t * (3.0 - 2.0 * t)) * np.asarray(delta, float)
