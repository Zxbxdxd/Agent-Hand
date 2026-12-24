"""Both arms report the same measured gate before adding the other hand.

The planning margin uses a predicted end pose over the current loaded foot
polygon. Recheck the measured COM after the first grasp, and again at execution.
"""

import math


def classify(margin, threshold, *, loaded=None):
    if loaded is not None and loaded < 2:
        return "both_feet_required"
    if margin is None or not math.isfinite(margin):
        return "unknown"
    return "sufficient" if margin >= threshold else "insufficient_margin"


def advise(response, minimum):
    query = response.get("query") or {}
    if query.get("side") != "right" or query.get("object_region") != "backrest_top":
        return response
    estimates = {}
    for row in response.get("assessments", []):
        diag = row.get("diagnostics") or {}
        balance = row.get("dynamic_balance") or diag.get("dynamic_balance") or {}
        end = balance.get("end_com_margin_m")
        if not row.get("candidate_id"):
            continue
        state = classify(end, minimum)
        rec = {
            "scope": "predicted_final_com_with_current_feet",
            "status": state,
            "end_com_margin_m": end,
            "minimum_required_at_second_grasp_m": minimum,
            "minimum_capture_margin_m": balance.get("minimum_capture_margin_m"),
            "physical_validation": False,
            "second_hand_checked": False,
            "guidance": (
                "Reposition before the first grip or choose another reviewed candidate."
                if state == "insufficient_margin"
                else "Check measured support and reach before adding a hand."
            ),
        }
        row["second_hand_stance"] = rec
        estimates[row["candidate_id"]] = rec
    for option in response.get("grip_options", []):
        key = option.get("id") or option.get("candidate_id")
        if key in estimates:
            option["second_hand_stance"] = estimates[key]
    chosen = (response.get("grasp_arguments") or {}).get("candidate_id")
    if chosen in estimates:
        response["second_hand_stance"] = estimates[chosen]
    return response


def entry(session, minimum):
    from rsi_metatron.agent_idle import balance_measurement

    b = balance_measurement(session, {}, 0.02)
    margin = b.get("com_margin_m")
    state = classify(margin, minimum, loaded=b.get("loaded_foot_count", 0))
    braking = session.robot.motion_mode == "brake"
    return {
        "prediction": False,
        "source": "current_stance",
        "foot_load_N": b.get("foot_normal_load_N"),
        "measured_com_margin_m": margin,
        "required_m": minimum,
        "status": state,
        "recheck_after_braking": braking,
        "recheck_before_execution": True,
        "blocked": not braking and state != "sufficient",
    }
