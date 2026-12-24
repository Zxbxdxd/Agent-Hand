"""Prefer a stance that leaves room for another arm at a shared edge.

This is a soft planning cost. Foot support, sweeps, reach and physical hand-off
remain separate, mandatory checks in the original controllers.
"""

from math import isfinite

# Leave some room for the COM to move between simulated planning and hand-off.
REFERENCE_M = 0.05
DESIRED_M = 0.044


def reserved(session, side):
    """Resolve the same registered feature used by grasp preparation."""
    from rsi_vision.grasp_regions import resolve_region

    if side != "right":
        return False
    entry = session.runtime["grasp_registry"][session.manipulation_id]
    region = resolve_region(entry, side=side)
    return bool(region and region.get("name") == "backrest_top")


def merit(dynamic, minimum):
    """Penalize a low terminal COM or dynamic capture margin, in metres."""
    end = dynamic.get("end_com_margin_m")
    capture = dynamic.get("minimum_capture_margin_m")
    if end is None or capture is None or not (isfinite(end) and isfinite(capture)):
        return {"status": "unknown", "cost": 4.0}
    if not 0 < minimum < DESIRED_M:
        raise ValueError("verify paired controller margin before planning")
    lack = max(0.0, DESIRED_M - end)
    gate_deficit = max(0.0, minimum - end)
    moving = max(0.0, 0.021 - capture)
    return {
        "status": "predicted",
        "cost": lack / 0.006 + gate_deficit / 0.003 + moving / 0.005,
        "minimum_required_at_second_grasp_m": minimum,
        "preferred_end_margin_m": DESIRED_M,
        "predicted_margin_m": end,
        "predicted_capture_margin_m": capture,
        "physical_validation": False,
    }
