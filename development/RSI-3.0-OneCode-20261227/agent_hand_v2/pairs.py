"""Bimanual geometry, simultaneous holds and explicit coverage of the joint preview."""
from __future__ import annotations

from itertools import product

import numpy as np

from .candidates import current
from .common import bound, check, digest, evidence, inv, number, pose, rigid
from .feedback import HOLD
from .planning import score
from .preview import intent_digest, _validated

ROLES = {
    "co_carry": {("carry", "carry")},
    "symmetric": {("hold", "hold"), ("manipulate", "manipulate")},
    "stabilize_manipulate": {("stabilize", "manipulate")},
    "carry_manipulate": {("carry", "manipulate")},
    "handover": {("hold", "receive")},
    "palm_support": {("support", "manipulate")},
}


def _rows(view, req, side, relation):
    bound(req["side"] == side, "pair_side")
    obj = view.object(req["object_ref"], bilateral=True)
    grip = None
    if req.get("grip_ref"):
        grip = view.get("grip", req["grip_ref"])
        bound(grip["side"] == side and grip["instance_id"] == obj["instance_id"]
              and grip["object_ref"] == req["object_ref"], "pair_grip_binding")
    if (req["role"] == "support"):
        s = view.get("support", req.get("support_ref"), optional=True)
        evidence(s and s["registered"] and s["side"] == side and
                 s["frame_id"] == view.binding.frame, "support_unregistered")
    if ((relation in ("carry_manipulate", "stabilize_manipulate") and req["role"] != "manipulate")
            or (relation == "handover" and req["role"] == "hold")):
        evidence(grip and grip["grip"] in HOLD and grip["stability"] == "stable_hold" and
                 grip["phase"] == "holding" and not grip["conflict"], "other_hand_unverified")
    if not req["candidate_ids"]:
        # A carried object outlives its old planning frame. Use the newly observed
        # grip pose, never revive a candidate/approval issued on the prior exposure.
        evidence(grip and grip["terminal_known"] and grip["sample"] and grip["grip"] in HOLD
                 and grip["stability"] == "stable_hold" and grip["phase"] == "holding"
                 and not grip["conflict"], "other_hand_unverified")
        measured = dict(candidate_id=req["grip_ref"], source="measured_hold", local_checked=True)
        return [(measured, pose(grip["sample"]["palm"]), 0.)], obj, grip
    result = []
    for cid in req["candidate_ids"]:
        c = current(view, cid)
        bound(c["object_ref"] == req["object_ref"] and c["side"] == side, "pair_candidate")
        if grip:
            bound(grip["candidate_id"] == cid, "held_candidate_changed")
        t = pose(obj["world_T_object"])
        grasp = [w for w in c["path"] if w["stage"] == "grasp"][-1]
        frame = t @ rigid(grasp["xyz_m"], grasp["orientation_xyzw"])
        result.append((c, frame, score(c)["total"]))
    return result, obj, grip


def simultaneous(left, right, minimum_ns):
    """Report overlap of actual paired windows, not the union of independent successes."""
    if not left or not right or left["clock"] != right["clock"]:
        return None
    if not all(r["grip"] in HOLD and r["stability"] == "stable_hold" and
               r["phase"] == "holding" and not r["conflict"] for r in (left, right)):
        return None
    start = max(r["last_paired_ns"]-r["duration_ns"] for r in (left, right))
    end = min(r["last_paired_ns"] for r in (left, right))
    return dict(duration_ns=max(0, end-start), verified=end > start and end-start >= minimum_ns)


def pair_key(view, req, left, right):
    return "pair-" + digest([view.binding.key(), left, right, intent_digest(req)])


def generate_bimanual_grasps(view, req, budget):
    rel = req["relation"]
    l, r = req["left_request"], req["right_request"]
    roles = (l["role"], r["role"])
    check(roles in ROLES[rel] or roles[::-1] in ROLES[rel], "pair_roles")
    left, obj_l, gl = _rows(view, l, "left", rel)
    right, obj_r, gr = _rows(view, r, "right", rel)
    same = obj_l["instance_id"] == obj_r["instance_id"]
    bound(same == (rel in ("co_carry", "symmetric", "handover")), "relation_instance")
    if same:
        bound(obj_l["cad_sha256"] == obj_r["cad_sha256"] and
              digest(obj_l["world_T_object"]) == digest(obj_r["world_T_object"]), "inconsistent_pair_pose")
    policy = view.get("pair_policy", rel)
    minimum = number(policy["minimum_separation_m"], 0)
    maximum = number(policy["maximum_separation_m"], minimum)
    check(type(policy["max_pairs"]) is int and policy["max_pairs"] >= 1 and
          type(policy["minimum_overlap_ns"]) is int and policy["minimum_overlap_ns"] > 0, "pair_policy")
    count = len(left)*len(right)
    pairs, failed, searched = [], [], 0
    previews = 0
    for (a, x, sa), (b, y, sb) in sorted(product(left, right), key=lambda p: -p[0][2]-p[1][2]):
        if budget.remaining() <= 0 or searched >= policy["max_pairs"]:
            break
        searched += 1
        gap = float(np.linalg.norm(x[:3, 3]-y[:3, 3]))
        key = pair_key(view, req, a["candidate_id"], b["candidate_id"])
        item = dict(pair_id=key, left=a["candidate_id"], right=b["candidate_id"],
                    left_source="measured_hold" if a.get("source") == "measured_hold" else "candidate",
                    right_source="measured_hold" if b.get("source") == "measured_hold" else "candidate",
                    left_T_right=(inv(x) @ y).tolist(), palm_separation_m=gap,
                    score=sa+sb, terms=dict(left=sa, right=sb), issued_plan=False)
        if not minimum <= gap <= maximum:
            failed.append(dict(item, reason="pair_collision" if gap < minimum else "pair_span",
                               margin_m=min(gap-minimum, maximum-gap), segment_index=0))
            continue
        pr = view.get("joint_preview", key, optional=True)
        status = "unknown"
        missing = ["joint_preview"]
        if pr:
            bound(pr["evaluated_state"] == view.binding.key() and pr["pair_id"] == key and
                  pr["intent_sha256"] == intent_digest(req), "joint_preview_binding")
            previews += 1
            expected = {"arms", "body", "joint_pair", "visibility", "environment", "support_geometry",
                        "self_collision", "hand_path", "other_hand", "contact"}
            if rel in ("carry_manipulate", "stabilize_manipulate", "co_carry"):
                expected.add("held_object")
            rows = [_validated(row, len(req["continuation"])) for row in pr["checks"]]
            evidence(pr["evidence_refs"], "joint_preview_missing")
            conflicts = [row for row in rows if row["status"] == "fail"]
            if conflicts:
                first = min(conflicts, key=lambda row: row["segment_index"])
                failed.append(dict(item, reason=first["reason"], segment_index=first["segment_index"],
                                   conflicts=conflicts))
                continue
            missing = []
            for i in range(len(req["continuation"])):
                valid = {row["domain"] for row in rows if row["status"] == "pass"
                         and row["side"] == "both" and row["segment_index"] == i}
                missing.extend(str(i)+"/"+name for name in sorted(expected-valid))
            if not missing and all(c["local_checked"] for c in (a, b)) and all(
                    row["status"] == "pass" for row in rows):
                status = "pass"
        pairs.append(dict(item, joint_status=status, missing=missing, preview_required=status != "pass"))
    pairs.sort(key=lambda p: (p["joint_status"] != "pass", -p["score"], p["pair_id"]))
    return dict(relation=rel, pairs=pairs, rank=[p["pair_id"] for p in pairs if p["joint_status"] == "pass"],
                failures=failed, search_complete=searched == count, searched=searched, unsearched=count-searched,
                full_previews=previews, stop_reason="complete" if searched == count else
                "budget_exhausted" if not budget.remaining() else "pair_cap",
                simultaneous=simultaneous(gl, gr, policy["minimum_overlap_ns"]), source_release_allowed=False,
                preserved_grips=[hand["grip_ref"] for hand in (l, r) if hand.get("grip_ref")],
                preview_required=not any(p["joint_status"] == "pass" for p in pairs))
