"""Compare two planted paths for one unchanged, caller-selected wrist and hand.

Only an explicit view goal requests this. Keep a viable framed route. When a
lift is cropped, test one additional, support-aware seed for the same endpoint.
Neither route receives motion authority from a camera estimate.
"""

import math
from dataclasses import replace
from time import perf_counter

AIM = 0.055
BALANCE_RESERVE_M = 0.035
SUPPORT_FLOOR_M = 0.015
CAPTURE_TOLERANCE_M = 0.003
BRANCH = "registered_view"


def finite(item):
    return type(item) in (float, int) and math.isfinite(item)


def summary(diagnostics, continuation, goal):
    view = continuation.get("lift_camera") or {}
    target = (view.get("neighbors") or {}).get(goal["object_id"]) or {}
    margin = target.get("margin_px")
    matched = (
        view.get("status") == "estimated"
        and view.get("authorizes_motion") is False
        and view.get("requires_new_localization") is True
        and target.get("observation_id") == goal["observation_id"]
        and finite(margin)
    )
    return {
        "branch": diagnostics["selected_branch"],
        "coordination_cost": diagnostics.get("coordination_cost"),
        "capture_margin_m": (diagnostics.get("dynamic_balance") or {}).get(
            "minimum_capture_margin_m"
        ),
        "predicted_weak_foot": diagnostics.get(
            "minimum_estimated_foot_weight_fraction"
        ),
        "path_possible": continuation.get("possible") is True,
        "margin_px": margin if matched else None,
        "framed": bool(matched and target.get("status") == "inside" and margin >= 0.0),
    }


def choice(original, alternative):
    """No relaxation of the original feasibility, load or sweep checks."""
    if original["path_possible"] and original["framed"]:
        return "kept_framed_path"
    if not finite(original["margin_px"]):
        return "unknown_original_view"
    if not alternative:
        return "no_alternative"
    if not alternative["path_possible"] or not alternative["framed"]:
        return "alternative_lift_unconfirmed"
    if not all(
        finite(row[key])
        for row in (original, alternative)
        for key in ("capture_margin_m", "coordination_cost", "predicted_weak_foot")
    ):
        return "unknown_support_or_cost"
    if alternative["capture_margin_m"] < max(
        SUPPORT_FLOOR_M, original["capture_margin_m"] - CAPTURE_TOLERANCE_M
    ):
        return "keep_capture_reserve"
    if not 0.05 < alternative["predicted_weak_foot"] <= 0.5:
        return "keep_loaded_stance"
    if not 0.0 <= alternative["coordination_cost"] <= original["coordination_cost"]:
        return "prefer_coordination"
    return BRANCH


def additional_path(session, candidate, points, aim):
    from rsi_metatron.grounded_grasp_plan import GroundedGraspInfeasible, _GraspPlanner
    from rsi_metatron.grounded_reach import solve_grounded

    side = candidate["side"]
    planner = _GraspPlanner(session, side, points)
    if planner.precontact is None or planner.shared_edge:
        return None, "view_branch_unavailable"
    solved = solve_grounded(
        session,
        side,
        planner.goals[-1],
        subdivisions=4,
        arm_first=True,
        balance_reserve_m=BALANCE_RESERVE_M,
        sightline=replace(aim, weight=AIM),
    )
    root, seed = planner.joint_seed(solved[-1])
    planner.fixed_reference = seed
    try:
        return planner._search([(root, seed, BRANCH)]), None
    except GroundedGraspInfeasible as refusal:
        return None, refusal.reason


def compare(session, candidate, points, result, aim):
    """Return a fresh result. The normal path (including support refinement)
    is produced by the original preview and remains untouched on rejection.
    """
    from .continuation import after_grasp

    start = perf_counter()
    goal = dict(candidate["preview"]["continuation"]["view_goal"])
    primary = result.get("path")
    decision = "no_primary_path"
    original = other = reason = None
    proposed = None
    if result.get("feasible") and primary:
        original = summary(
            primary["diagnostics"], after_grasp(session, candidate, primary), goal
        )
        decision = choice(original, None)
        if decision == "no_alternative":
            proposed, reason = additional_path(session, candidate, points, aim)
            if proposed:
                other = summary(
                    proposed["diagnostics"],
                    after_grasp(session, candidate, proposed),
                    goal,
                )
                decision = choice(original, other)
    selected = decision == BRANCH
    chosen = proposed if selected else primary
    details = dict(chosen["diagnostics"] if chosen else result["diagnostics"])
    details["view_posture"] = {
        "goal": goal,
        "is_soft_preference": True,
        "weight": AIM,
        "reserve_target_m": BALANCE_RESERVE_M,
        "branch_selected": selected,
        "decision": decision,
        "primary": original,
        "alternate": other,
        "alternate_failure": reason,
        "visibility_confirmed": False,
        "authorizes_motion": False,
    }
    final = dict(result, diagnostics=details)
    if chosen:
        final["path"] = dict(chosen, diagnostics=details)
    overhead = perf_counter() - start
    old = result["solver_timing"]
    final["solver_timing"] = dict(
        old, view_comparison_s=overhead, total_s=old["total_s"] + overhead
    )
    return final
