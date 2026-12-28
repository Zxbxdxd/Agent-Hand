"""Read-only protocol adapters. All returned references are evidence, not plans."""
from __future__ import annotations

from rsi3_harness import explain_preview
from rsi3_harness.diagnostics import effective_plan

from . import SIDES
from .common import bound, check, digest, evidence, finite


def _time(meter, duration):
    if not finite(meter) or not finite(duration):
        return False
    return abs(meter-duration) < 1e-7


def prove_preview(args, response, before):
    """Check identities and declared timings using original paths and segment numbering.

    No promise of authority or joint clearance. This is an explanation of a receipt.
    """
    v = before.get("vision") or {}
    ref = v.get("frame_id")
    evidence(ref and v.get("stale") is False and v.get("calibration") == "current"
             and v.get("source") == "sam3_wapr_rgbd", "observation_not_current")
    evidence(response.get("completed") is True and response.get("status") == "completed"
             and isinstance(response.get("assessment"), dict), "preview_missing")
    selected = effective_plan(args, response)
    original = response["assessment"]
    result = dict(frame_id=ref, motion_authorized=False, feasible=original.get("feasible"),
                  host_issues=list(original.get("issues", [])), input_sha256=digest(args),
                  returned_path_sha256=digest(selected) if selected else None,
                  mode=args.get("clearance_mode", "direct" if "segments" in args else "plan_id"),
                  candidates=[], path=[], missing=[], first_failure=None)
    if "segments" not in args:
        check(set(args) == {"observation_id"}, "chair_protocol")
        bound(args["observation_id"] == response.get("observation_id") == ref, "chair_frame")
        frames = v.get("registration_frames")
        if frames is None:
            result["missing"].append("bilateral_frame_declaration")
        else:
            bound(all(frames.get(k) == ref for k in ("chair", "left", "right")), "chair_hand_frame")
        if not selected:
            result["missing"].append("plan_id")
        result["missing"].append("chair_internal_candidate_ids")
        return result
    check(set(args) <= {"segments", "clearance_mode"} and result["mode"] in ("direct","approach","retract"),
          "segment_protocol")
    d = explain_preview(args, response, before)
    env = original.get("environment") or {}
    if env.get("frame_id") is not None:
        bound(env["frame_id"] == ref and not env.get("stale"), "environment_frame")
    if not env.get("checked"):
        result["missing"].append("environment_check")
    if not selected:
        result["missing"].append("clear_segments")
        # Do not substitute the proposed segments for any unavailable expansion.
        return result
    envelope = response.get("plan_envelope") or []
    bindings = response.get("registration_bindings") or []
    actual = selected["segments"]
    if len(envelope) != len(actual):
        result["missing"].append("segment_envelope")
    if len(bindings) != len(actual):
        result["missing"].append("segment_bindings")
    events = []
    for i, segment in enumerate(actual):
        rec = dict(segment_index=i, label=segment.get("label"), duration_s=segment.get("seconds"),
                   settle_s=segment.get("settle_s", 0.), arm_clearance={}, candidate_ids={})
        for side in SIDES:
            c = (segment.get(side) or {}).get("candidate")
            if not c:
                continue
            rec["candidate_ids"][side] = c
            if i >= len(bindings):
                result["missing"].append("candidate_binding")
                continue
            row = bindings[i].get(side) or {}
            if row.get("candidate") is None:
                result["missing"].append("candidate_binding")
                continue
            reg = (v.get("registered") or {}).get(row["object_id"])
            bound(c == row["candidate"] and reg and reg["frame_id"] == row["frame_id"] == ref
                  and reg["observation_id"] == row["observation_id"]
                  and row["source"] == reg["source"] == "sam3_wapr_rgbd"
                  and row["instance_id"] == reg["instance_id"] and row["pose_source"] == "current"
                  and reg["pose_source"] == "current" and row["calibration"] == reg["calibration"] == "current"
                  and row["frame_time_s"] == reg["frame_time_s"] == row["depth_time_s"] == reg["depth_time_s"]
                  and row["object_id"] not in v.get("invalidated", {}), "candidate_binding")
            if c not in result["candidates"]:
                result["candidates"].append(c)
        if len(envelope) == len(actual):
            row = envelope[i]
            if row.get("requested_s") is not None:
                bound(_time(row["requested_s"], rec["duration_s"]), "changed_duration")
            rec["tilt_margin_deg"] = row.get("tilt_margin_deg")
            for side in SIDES:
                arm = row.get("arm_clearance", {}).get(side) or {}
                rec["arm_clearance"][side] = {k: arm.get(k) for k in
                                              ("joint", "min_rad", "tick", "end_wrist_room_rad")}
                if finite(arm.get("min_rad")) and arm["min_rad"] < 0:
                    events.append(dict(reason="joint_limit", segment_index=i, tick=arm.get("tick"),
                                       side=side, margin=arm["min_rad"], unit="rad", axis=arm.get("joint")))
        result["path"].append(rec)
    for e in d["evidence"]:
        if e["level"] not in ("rejection", "obstructed"):
            continue
        j = e.get("segment")
        events.append(dict(reason=e.get("reason") or e["kind"], source=e["source"], side=e.get("side"),
                     segment_index=j-1 if type(j) is int and j>0 else None, original_segment=j,
                     tick=e.get("display_tick"), obstacle=e.get("obstacle"), missing=e.get("missing", [])))
    def order(x):
        return tuple(a if type(a) is int else 10**8 for a in (x.get("segment_index"), x.get("tick")))
    result["first_failure"] = min(events, key=order) if events else None
    if result["feasible"] is False and not events:
        result["missing"].append("first_conflict_interval")
    result["missing"] = sorted(set(result["missing"]))
    return result

def reconcile_execution(approval_args, preview, attempt_args, response):
    """A host refusal can supersede a positive preview even for identical segments."""
    effective = effective_plan(approval_args, preview)
    exact = effective is not None and digest(effective) == digest(attempt_args)
    positive = (preview.get("status") == "completed" and preview.get("completed") is True and
                preview.get("assessment", {}).get("feasible") is True and
                preview.get("assessment", {}).get("issues") == [])
    out = dict(protocol="segments" if "segments" in approval_args else "plan_id",
               exact_plan=exact, preview_accepted=positive, motion_authorized=False, automatic_retry=False,
               physics_advanced=response.get("physics_advanced"),
               physical_state_changed=response.get("physical_state_changed"),
               raw_code=response.get("reason") or response.get("error"), stage="execution",
               executed=None, contact_verified=None, cause_identified=False, conflicting_link=None,
               preserve_prior_approval=False, missing=[])
    if not exact or not positive:
        out.update(reason="no_matching_approved_plan", missing=["matching_approval"])
    elif (response.get("physical_state_unknown") or response.get("protection_triggered") or
          response.get("physical_lock") or response.get("dispatch") == "unknown"):
        out.update(reason="reconcile_dispatch", missing=["known_delivery_and_terminal_state"])
    elif (response.get("status") == "declined" and response.get("declined") is True and
          response.get("physical_state_changed") is False and not response.get("execution_status")):
        out.update(reason="preexecution_refused", executed=False,
                   missing=["recheck_witness", "first_conflict_segment", "conflicting_link"])
    elif response.get("execution_status") == "obstructed":
        out.update(reason="obstructed", missing=["verified_terminal_prefix"])
    elif response.get("execution_status") == "completed" and response.get("status")=="completed":
        out.update(reason="check_postconditions", missing=["independent_outcome"])
    else:
        out.update(reason="reconcile_dispatch", missing=["confirmed_execution_status"])
    return out
