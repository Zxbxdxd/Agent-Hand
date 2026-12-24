"""Bounded feedback during a two-handed translation on the simulated edge.

Only the same ten simulated normal-load channels used by the common stack
enter this adapter. This is never a pressure-free or hardware controller.
An originally untouched digit cannot become a new grasp. A lost grasp remains
the responsibility of the existing stop / recovery supervisor.
"""

import numpy as np


def update(initial, filtered, correction):
    first, actual, trim = (
        np.asarray(a, float) for a in (initial, filtered, correction)
    )
    if any(
        a.shape != (2, 5) or not np.isfinite(a).all() for a in (first, actual, trim)
    ):
        raise ValueError("expected finite thumb to pinky readings for each hand")
    if np.any(first < 0) or np.any(actual < 0):
        raise ValueError("negative pressure magnitude")
    live = first >= 0.1
    # The initial is often almost unloaded while the chair is stationary.
    # Reserve opposing contact on loaded pads before the forward transient.
    target = np.array([4.2, 1.6, 1.6, 1.6, 1.6])
    demand = np.where(live, np.maximum(first, target), 0.0)
    delta = np.clip(0.005 * (demand - actual) - 0.015 * trim, -0.009, 0.009)
    out = np.where(live, np.clip(trim + delta, -0.055, 0.085), 0.0)
    return out, demand
