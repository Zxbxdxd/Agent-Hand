"""Optional Z review on an explicit preview with current visual registrations.

Only the old pose has been swept. Any proposal needs an independent complete
preview; a nearest-point distance budget does not bound a new IK branch.
"""

from copy import deepcopy

from . import support_query,surface_instance as masks
from .common import digest, require, rigid, scalar

FIELD = "support_review"
FIELDS = ("support_id", "support_observation_id", "gap_m")
RULE = "placement-release-review/1"


def extend(tool):
    args = support_query.schema()["parameters"]["properties"]
    tool["parameters"]["properties"][FIELD] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {k: deepcopy(args[k]) for k in (*FIELDS, masks.KEY)},
        "required": list(FIELDS),
    }
    tool["description"] += (
        " Optional support_review assesses height and interference on a fresh support frame. "
        "No pose is substituted. Only for acceptance=supported, it may propose a different Z for "
        "a new preview. Do not execute or reuse the old token for a proposal. An unsafe or "
        "unknown review withholds place_arguments for that option."
    )


def parse(req, vision):
    if FIELD not in req:
        return None
    require(vision, "vision_session_required", "source_mismatch")
    extra = req[FIELD]
    require(type(extra) is dict and set(extra)-{masks.KEY} == set(FIELDS), "support_review_fields")
    masks.requested(extra)
    import re

    for k, regex in (
        ("support_id", r"[A-Za-z0-9_]{1,96}"),
        ("support_observation_id", "[a-f0-9]{32}"),
    ):
        require(type(extra[k]) is str and re.fullmatch(regex, extra[k]), k)
    scalar(extra["gap_m"], "gap_m", 0.0, 0.015)
    return deepcopy(extra)


def classify(height, assessment, mode, request):
    """Internal comparison of two provider results. No caller-supplied estimates."""
    result = {
        "schema": RULE,
        "authorizes_motion": False,
        "physics_advanced": False,
        "measured_support": None,
        "executed": False,
        "checked_new_path": False,
        "proposal": None,
        "automatic_choice": False,
        "requires_new_preview": True,
        "registration": request["support_observation_id"],
        "next_skill": "preview_held_placement",
    }

    def end(status, why, **info):
        return {**result, "status": status, "reason": why, **info}

    if not height.get("completed"):
        return end(
            "unknown",
            height.get("reason", "height_unavailable"),
            height_status=height.get("status"),
            next_skill=height.get("next_skill", "observe"),
        )
    ev = height.get("evidence") or {}
    require(
        height.get("evidence_sha256") == digest(ev)
        and ev.get("request") == request
        and height.get("authorizes_motion") is False
        and not height.get("physics_advanced"),
        "estimate_identity",
        "source_mismatch",
    )
    endpoint = rigid(request["world_T_object"])
    result.update(
        estimate_sha256=height["evidence_sha256"],
        support_time_s=ev["support_time_s"],
        original_gap_m=height["proposed_gap_m"],
        requested_gap_m=request["gap_m"],
    )
    if not assessment.get("kinematic"):
        return end("revise", "path_not_confirmed")
    require(
        assessment["endpoint"] == request["world_T_object"],
        "preview_endpoint",
        "source_mismatch",
    )
    withdrawal = assessment.get("withdraw") or {}
    sweep = withdrawal.get("adjacent_cad") or {}
    pair = {
        "object_id": request["support_id"],
        "observation_id": request["support_observation_id"],
    }
    if pair not in sweep.get("registered", []) or sweep.get("missing"):
        return end("unknown", "registered_sweep_incomplete", next_skill="observe")
    result["path_limitations"] = list(sweep.get("limitations", []))
    phases = sweep.get("by_phase") or {}
    if not all(k in phases for k in ("lower", "open", "withdraw")):
        return end("unknown", "phase_margin_unknown")
    registered = {(r["object_id"], r["observation_id"]) for r in sweep["registered"]}
    gaps = {}
    for phase, row in phases.items():
        if (
            row.get("object_id"),
            row.get("observation_id"),
        ) not in registered or row.get("phase") != phase:
            return end("unknown", "phase_registration_changed")
        gaps[phase] = scalar(row.get("gap_m"), "clearance_m")
    reserve = scalar(sweep["reserve_m"], "clearance_reserve", 0.0, 0.1)
    margin = min(gaps.values())
    result.update(
        sampled_margin_m=margin,
        reserve_m=reserve,
        critical_phase=min(gaps, key=gaps.get),
    )
    if not (
        withdrawal.get("clear") is True
        and sweep.get("clear") is True
        and sweep.get("status") == "predicted"
        and margin >= reserve
    ):
        return end(
            "revise",
            "arm_or_finger_clearance",
            tightest_body=phases[result["critical_phase"]].get("body"),
        )
    air = scalar(height["proposed_gap_m"], "gap_m")
    if air < 0:
        return end("revise", "predicted_intersection")
    if air <= max(0.012, 2 * request["gap_m"]):
        return end(
            "observed",
            "no_large_vertical_gap",
            requires_new_preview=False,
            next_skill=None,
        )
    if mode != "supported":
        return end("revise", "pose_requires_explicit_retargeting")
    # A filter on existing samples. Has no claim about the new sweep.
    correction = min(air - request["gap_m"], margin - reserve, 0.020)
    if correction < 0.001:
        return end("revise", "insufficient_margin_for_lower_goal")
    target = endpoint.copy()
    target[2, 3] -= correction
    return end(
        "review_only",
        "high_release_gap",
        proposal={
            "world_T_object": target.tolist(),
            "delta_z_m": -correction,
            "predicted_gap_m": air - correction,
            "use": "new_preview_only",
            "keep_registered_clearance_gate": True,
        },
    )


def annotate(session, args, options, extra):
    """Run before creating preview tokens. Never offer a different pose."""
    for row, pose in zip(options, args["world_T_objects"], strict=True):
        req = {
            **extra,
            "payload_id": session.manipulation_id,
            "payload_observation_id": session.registered_observation,
            "world_T_object": pose,
        }
        result = support_query.query(session, req)
        row[FIELD] = classify(result, row, args.get("acceptance", "pose"), req)
        if row[FIELD]["status"] != "observed":
            row.pop("place_arguments", None)
        elif masks.requested(extra) and row.get("place_arguments"):
            proof=result["evidence"]["support_sampling"]
            row[FIELD]["support_sampling"]=proof
            row[masks.TOKEN]={"request":deepcopy(req),"estimate_sha256":result["evidence_sha256"]}
    return options
