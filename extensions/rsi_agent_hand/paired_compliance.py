"""Continuously weight palm and grip point impedance by measured reach.

Use exactly one law at each endpoint. The same two-arm trajectory, hand
side, chosen digits, balanced contact requirement, step and motor bounds
apply throughout. No branch requests extra actions or replaces the grasp.
"""

from . import paired_grip as grip
from . import paired_tracking as wrist
from .paired_balance import gains


def freeze(cache, c, displacement, duration, balance):
    skew, _ = gains(balance["midpoint_torso_y_m"], balance["descent_m"])
    alpha = abs(float(skew))
    if not 0 <= alpha <= 1:
        raise ValueError("invalid reach weight")
    state = (wrist if alpha == 1.0 else grip).freeze(cache, c, displacement, duration)
    state["palm_weight"] = alpha
    return state


def effort(c, state):
    alpha = state["palm_weight"]
    if alpha == 0.0:
        return grip.effort(c, state)
    if alpha == 1.0:
        return wrist.effort(c, state)
    if not 0.0 < alpha < 1.0:
        raise ValueError("invalid reach weight")
    # Convex combination of two corrections already limited per arm motor.
    # Do not add them or change the physical motor limits.
    return (1.0 - alpha) * grip.effort(c, state) + alpha * wrist.effort(c, state)
