"""Public v2 stage templates. Each requires a separate explicit Agent decision.

Only the function sources below cross into restricted cells. The builder is a
host-side exporter, not an operation available to an experiment model.
"""
from copy import deepcopy
from inspect import getsource


def pick(robo, obs, plan):
    if (plan.get("approve") != "first_ready_then_vertical_lift"
            or obs.get("time_s") is None or plan.get("approved_at_s") != obs["time_s"]):
        return {"ok": False, "reason": "decision_required"}
    methods = robo.helper_info()
    if not methods.get("signatures") or any(
        robo.helper_info(method).get("available") is False
        for method in ("hand_facts", "grasp_facts", "validate_call")
    ):
        return {"ok": False, "reason": "helpers_unavailable"}
    query = plan.get("prepare") or {}
    lift = plan.get("lift") or {}
    side = query.get("side")
    obj = query.get("object_id")
    oid = query.get("observation_id")
    if not obj or side not in ("left", "right") or not oid:
        return {"ok": False, "reason": "missing_pick_request"}
    reg = obs.get("registered_grasp_object") or {}
    state = robo.hand_facts(obs, side, obj)
    if (not oid or reg.get("object_id") != obj or reg.get("observation_id") != oid
            or state.get("occupied") is not False or state.get("conflict") is not False
            or side != lift.get("side") or query.get("auto_raise")
            or query.get("precheck_start") is not True or query.get("preview_scope") != "first_ready"
            or lift.get("lift_profile") != "vertical" or not lift.get("height_m")
            or lift["height_m"] != (query.get("continuation") or {}).get("lift_m")):
        return {"ok": False, "reason": "pick_precondition"}
    for name, args in (("prepare_grasp", query), ("lift_grasp", lift)):
        if "handle_errors" in args or robo.validate_call(name, args).get("valid") is not True:
            return {"ok": False, "reason": "invalid_arguments", "skill": name}
    prep = robo.call("prepare_grasp", **query)
    facts = robo.grasp_facts(prep, side=side, object_id=obj, observation_id=oid)
    check = prep.get("start_check") or {}
    if (prep.get("completed") is not True or prep.get("physics_advanced") is not False
            or check.get("status") != "proceed_to_preview" or check.get("side") != side
            or check.get("observation_id") != oid or facts.get("ready") is not True
            or facts.get("has_candidate") is not True
            or any(facts.get("matches", {}).get(k) is not True for k in ("side", "object_id", "observation_id"))):
        return {"ok": False, "reason": prep.get("reason") or "preparation_not_confirmed",
                "status": prep.get("status"), "start_check": check,
                "proposal_only": prep.get("hand_correction")}
    cmd = prep["grasp_arguments"]
    candidate = prep.get("candidate_id")
    rows = [r for r in prep.get("grip_options", []) if r.get("id") == candidate]
    if (not candidate or len(rows) != 1 or rows[0].get("continuation_possible") is not True
            or rows[0].get("predicted_capture_margin_m") is None
            or rows[0]["predicted_capture_margin_m"] <= 0
            or rows[0].get("grasp_arguments") != cmd
            or cmd.get("side") != side or cmd.get("candidate_id") != candidate
            or cmd.get("observation_id") != oid or cmd.get("action", "grasp") != "grasp"
            or "handle_errors" in cmd or robo.validate_call("grasp_object", cmd).get("valid") is not True):
        return {"ok": False, "reason": "candidate_or_lift_not_confirmed"}
    grasp = robo.call("grasp_object", **cmd)
    hand = robo.hand_facts(grasp.get("observation") or {}, side, obj)
    if (grasp.get("completed") is not True or grasp.get("physics_advanced") is not True
            or grasp.get("object_id") != obj or grasp.get("registered_observation_id") != oid
            or grasp.get("candidate_id") != candidate or grasp.get("contact_established") is not True
            or hand.get("bound") is not True or hand.get("conflict") is not False
            or hand.get("opposed_touch") is not True
            or ((grasp.get("observation") or {}).get("hand_resources", {})
                .get(side, {}).get("candidate_contact_at_squeeze") is not True)):
        return {"ok": False, "reason": "grasp_unconfirmed", "candidate_id": candidate}
    receipt = robo.call("lift_grasp", **lift)
    hand = robo.hand_facts(receipt.get("observation") or {}, side, obj)
    held = (receipt.get("completed") is True and receipt.get("physics_advanced") is True
            and receipt.get("object_id") == obj and receipt.get("registered_observation_id") == oid
            and receipt.get("opposed_contact") is True and receipt.get("stable_hold") is True
            and receipt.get("stable_off_surface") is True and receipt.get("final_pose_passed") is True
            and hand.get("stable_hold") is True and hand.get("bound") is True
            and hand.get("conflict") is False)
    return {"ok": held, "candidate_id": candidate, "side": side, "object_id": obj,
            "reason": "stable_hold" if held else "lift_unconfirmed"}


def place(robo, obs, plan):
    if (plan.get("approve") != "first_reviewed_placement"
            or obs.get("time_s") is None or plan.get("approved_at_s") != obs["time_s"]):
        return {"ok": False, "reason": "decision_required"}
    methods = robo.helper_info()
    if not methods.get("signatures") or any(
        robo.helper_info(method).get("available") is False
        for method in ("hand_facts", "validate_call", "placement_facts")
    ):
        return {"ok": False, "reason": "helpers_unavailable"}
    p = plan.get("preview") or {}
    side, obj, cid = p.get("side"), plan.get("object_id"), plan.get("candidate_id")
    if not obj or not cid or side not in ("left", "right"):
        return {"ok": False, "reason": "missing_placement_request"}
    review = p.get("support_review") or {}
    hand = robo.hand_facts(obs, side, obj)
    if (hand.get("bound") is not True or hand.get("stable_hold") is not True
            or hand.get("opposed_touch") is not True
            or hand.get("conflict") is not False or not review.get("support_id")
            or not review.get("support_observation_id") or p.get("placement_scope") != "first_ready"
            or p.get("require_neighbor_clearance") is not True or "handle_errors" in p
            or robo.validate_call("preview_held_placement", p).get("valid") is not True):
        return {"ok": False, "reason": "placement_precondition"}
    reply = robo.call("preview_held_placement", **p)
    offers = [r for r in reply.get("assessments", []) if r.get("place_arguments")]
    registered = (reply.get("binding") or {}).get("registered") or {}
    if (reply.get("completed") is not True or reply.get("physics_advanced") is not False
            or reply.get("candidate_id") != cid or len(offers) != 1
            or registered.get(review["support_id"]) != review["support_observation_id"]):
        return {"ok": False, "reason": "no_bound_offer"}
    row = offers[0]
    index = row["index"]
    cmd = row["place_arguments"]
    target = cmd.get("placement") or {}
    if (row.get("kinematic") is not True or (row.get("support_review") or {}).get("status") != "observed"
            or index < 0 or index >= len(p["world_T_objects"]) or cmd.get("side") != side
            or target.get("world_T_object") != p["world_T_objects"][index]
            or target.get("acceptance") != p.get("acceptance", "pose")
            or cmd.get("approach_clearance_m") != p.get("approach_clearance_m", .06)
            or cmd.get("action") != "place" or not cmd.get("placement_preview_id")
            or "handle_errors" in cmd or robo.validate_call("grasp_object", cmd).get("valid") is not True):
        return {"ok": False, "reason": "offer_mismatch"}
    result = robo.call("grasp_object", **cmd)
    flags = robo.placement_facts(result)
    if flags.get("withdrawn") is None:
        flags["withdrawn"] = (result.get("withdrawal") or {}).get("completed")
    done = (result.get("object_id") == obj and all(
        flags.get(field) is True for field in ("completed", "released", "detached", "fully_opened", "supported", "stable", "withdrawn")
    ) and (target["acceptance"] != "pose" or flags.get("exact_pose_matched") is True))
    return {"ok": done, "candidate_id": cid, "index": index,
            "reason": "placement_confirmed" if done else "placement_requires_review",
            "facts": flags}


def stage(kind):
    if kind not in ("pick", "place"):
        raise ValueError("pick or place")
    fn, consent = ((pick, "first_ready_then_vertical_lift") if kind == "pick"
                   else (place, "first_reviewed_placement"))
    key = "agent_hand_" + kind
    pre = {"all": [{"eq": [{"path": f"ctx.{key}.approve"}, consent]},
                   {"eq": [{"path": f"ctx.{key}.approved_at_s"}, {"path": "obs.time_s"}]}]}
    post = {"eq": [{"path": f"ctx.{key}_result.ok"}, True]}
    code = getsource(fn) + f"\nctx['{key}_result'] = {kind}(robo, obs, ctx['{key}'])"
    return {"id": key, "pre": pre, "post": post, "code": f"stage.run_cell('{kind}')",
            "cells": [{"id": kind, "pre": deepcopy(pre), "post": deepcopy(post), "code": code}]}

