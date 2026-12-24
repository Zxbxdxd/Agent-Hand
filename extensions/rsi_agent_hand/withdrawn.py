"""Separate a verifiably empty hand from an unknown placement outcome.

No new sensing is inferred. This information can only authorize a request to
stand upright for another view. Hand occupancy, the public loss event and all
independent release/support verdicts remain unchanged.
"""

import math


def record(session, side, binding, evidence, receipts, release_s):
    event = (getattr(session, "_hand_events", {}) or {}).get(side, {})
    evidence["withdrawal_event"] = {
        "prior": event.get("state"),
        "same_object": event.get("object_id") == binding.get("object_id"),
        "observed_exit": any(step.get("phase") == "withdraw" for step in receipts),
        "separation_time_s": release_s,
    }
    if (
        side not in ("left", "right")
        or binding.get("side") != side
        or not binding.get("object_id")
        or event.get("object_id") != binding.get("object_id")
        or event.get("state") not in ("lost", "slipped", "settled_off_target")
        or any(
            evidence.get(k) is not True
            for k in ("opening_started", "fully_opened", "released", "detached")
        )
        or not any(step.get("phase") == "withdraw" for step in receipts)
        or not (evidence.get("withdrawal") or {}).get("completed")
        or release_s is None
    ):
        return
    t = float(session.data.time)
    if not binding.get("start_time_s", math.inf) <= release_s <= t:
        return
    proof = {
        "side": side,
        "object_id": event["object_id"],
        "released_s": float(release_s),
        "withdrawn_s": t,
        "support": evidence.get("supported"),
        "stable": evidence.get("stable"),
        "purpose": "empty_hand_view_recovery",
    }
    session._hand_events = {**session._hand_events, side: {**event, "withdrawn": proof}}
    evidence["empty_for_reobservation"] = True


def eligibility(session, hands):
    """Narrow copy for the empty-hand posture check, always followed by live guards."""
    out = hands.copy()
    for side, h in hands.items():
        if (
            h.get("state") != "lost"
            or h.get("occupied") is not False
            or h.get("fingers") != []
        ):
            continue
        event = (getattr(session, "_hand_events", {}) or {}).get(side, {})
        proof = event.get("withdrawn") or {}
        stamp = proof.get("withdrawn_s")
        if (
            event.get("state") in ("lost", "slipped", "settled_off_target")
            and proof.get("purpose") == "empty_hand_view_recovery"
            and proof.get("side") == side
            and h.get("object_id")
            and proof.get("object_id") == event.get("object_id") == h.get("object_id")
            and type(stamp) is float
            and 0.0 <= float(session.data.time) - stamp <= 8.0
        ):
            out[side] = {**h, "state": "free", "verified_exit": True}
    return out
