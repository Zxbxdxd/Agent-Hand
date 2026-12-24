"""Stop a loaded placement on loss of its own hand's contact.

This adapter belongs to the *instrumented simulator*. It consumes one bit from
the existing target-specific tactile pass. A missing sensor, a gap in sampling
or an identity change is an unknown observation, never proof of separation.
No object transform, evaluator, pressure magnitude or success signal is read.
"""

import math

WINDOW_S = 0.060
TICK_S = 0.020
EPS = 1.0e-7


def enabled(state):
    return bool(
        state
        and state.get("action") == "place"
        and state.get("path_stage") in ("carry", "lower")
        and not state.get("opening_started")
        and not state.get("path_frozen")
    )


def advance(state, side, object_id, t, any_touch):
    """Use the ordinary 50 Hz controller clock, sharing a window across carry → lower."""
    if not enabled(state):
        return
    binding = state.get("release_binding") or {}
    history = state.setdefault(
        "contact_continuity",
        {
            "side": binding.get("side"),
            "object_id": binding.get("object_id"),
            "source": "simulated_bound_touch",
            "last_s": binding.get("start_time_s"),
            "absent_from_s": None,
            "samples": 0,
            "outcome": None,
            "absence_s": None,
        },
    )
    if history["outcome"] is not None:
        return
    if (
        side not in ("left", "right")
        or state.get("side") != side
        or not object_id
        or side != history["side"]
        or object_id != history["object_id"]
        or binding.get("side") != side
        or binding.get("object_id") != object_id
    ):
        history["outcome"] = "placement_binding_changed"
        return
    last = history["last_s"]
    if (
        type(any_touch) is not bool
        or not isinstance(last, (float, int))
        or not math.isfinite(last)
        or not math.isfinite(t)
        or t < last - EPS
        or t > last + TICK_S + EPS
    ):
        history["outcome"] = "placement_contact_unknown"
        return
    if t - last <= EPS:
        return
    history.update(last_s=t, samples=history["samples"] + 1)
    if any_touch:
        history.update(absent_from_s=None, absence_s=0.0)
        return
    if history["absent_from_s"] is None:
        history["absent_from_s"] = t
    history["absence_s"] = t - history["absent_from_s"]
    if history["absence_s"] >= WINDOW_S - EPS:
        history["outcome"] = "placement_object_detached"


def sample(session, bindings, touching):
    """Called by the existing contact pass once per observation. Never scan contacts again."""
    state = getattr(session.robot, "shared_wrist", None)
    if not enabled(state):
        return
    side = state.get("side")
    slot = bindings.get(side)
    advance(
        state,
        side,
        slot[2] if slot else None,
        float(session.data.time),
        side in touching if slot else None,
    )


def check_tick(session, side, phase, frames):
    """On rejection the surrounding action freezes its wrist path, returns and does not retry."""
    state = getattr(session.robot, "shared_wrist", None)
    if not enabled(state):
        return
    h = state.get("contact_continuity") or {}
    now = float(session.data.time)
    reason = h.get("outcome")
    if reason is None and (
        side != h.get("side") or not h.get("samples") or abs(now - h["last_s"]) > EPS
    ):
        reason = "placement_contact_unknown"
    if reason is None:
        return
    state["placement_diagnostic"] = {
        "phase": phase,
        "frames": frames,
        "stop_s": now,
        "reason": reason,
        "continuity": dict(h),
        "support_after_loss": None,
        "action": "observe_before_replanning",
        "replay_allowed": False,
        "release_commanded": False,
    }
    raise RuntimeError(reason)


def separate_receipt(result):
    """Pre-open loss has physical detachment but no commanded, completed release."""
    detail = result.get("placement_diagnostic") or {}
    reason = detail.get("reason")
    if not reason or result.get("opening_started") or reason != result.get("error"):
        return
    if reason in (
        "placement_object_detached",
        "placement_binding_changed",
        "placement_contact_unknown",
    ):
        lost = reason == "placement_object_detached"
        result.update(
            detached=True if lost else None,
            released=False,
            fully_opened=False,
            uncommanded_detachment=True if lost else None,
            stable_hold=False if lost else None,
            requires_new_observation=True,
            replay_allowed=False,
            task_confirmed=None,
        )
