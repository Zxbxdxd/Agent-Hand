"""Read-only proposals. They cannot be converted to motion without new host planning."""
from __future__ import annotations

from .calibration import limits
from .candidates import current
from .common import bound, check, clone, digest, evidence, number
from .feedback import HOLD


def _usable(view, ref, *, allow_weak=False, allow_slip=False):
    rec = view.get("grip", ref)
    evidence(rec["terminal_known"] and rec["submission"] is not None and not rec["conflict"]
             and rec["phase"] == "holding", "state_unknown")
    evidence(rec["grip"] in HOLD or (allow_weak and rec["grip"] == "contact_likely")
             or (allow_slip and rec.get("established_before") and rec["stability"].startswith("slip")
                 and rec["grip"] == "contact_likely"),
             "state_unknown")
    evidence(allow_slip or not rec["stability"].startswith("slip"), "slip_requires_review")
    return rec


def _receiver(view, ref, source):
    evidence(ref, "receiver_unverified")
    r = view.get("grip", ref)
    evidence(r["side"] != source["side"] and r["instance_id"] == source["instance_id"]
             and r["grip"] in HOLD and r["stability"] == "stable_hold" and
             r["phase"] == "holding" and r["terminal_known"] and not r["conflict"] and
             r["object_following"] is True and r["clock"] == source["clock"] and
             max(r["last_paired_ns"], source["last_paired_ns"]) <=
             min(r["valid_until_ns"], source["valid_until_ns"]), "receiver_unverified")
    overlap_start = max(x["last_paired_ns"]-x["duration_ns"] for x in (r,source))
    overlap_end = min(x["last_paired_ns"] for x in (r,source))
    evidence(overlap_end > overlap_start, "receiver_unverified")
    return r


def _support(view, ref, grip):
    evidence(ref, "support_unregistered")
    s = view.get("support", ref, optional=True)
    evidence(s and s["registered"] is True and s["frame_id"] == view.binding.frame
             and s["target_id"] == grip["object_id"] and s["instance_id"] == grip["instance_id"],
             "support_unregistered")
    evidence(s.get("verified_support") is True and s.get("evidence_ref"), "unsupported_load")
    return s


def refine_grasp(view, req, budget):
    c = current(view, req["candidate_id"])
    g = _usable(view, req["grip_ref"], allow_weak=True)
    bound(g["candidate_id"] == c["candidate_id"] and g["side"] == c["side"] and
          g["instance_id"] == c["instance_id"] and g["object_ref"] == c["object_ref"],
          "candidate_feedback_mismatch")
    p = view.get("profile", g["profile_ref"])
    bound(g["profile_ref"] == c["profile_ref"])
    rules = view.get("rules", g["baseline_ref"])
    bound(digest(rules) == g["rules_sha256"])
    active = set(req["allowed_drives"])
    bounds = {r["drive"]: r for r in req["adjustment_bounds"]}
    check(len(bounds) == len(req["adjustment_bounds"]) and active == bounds.keys()
          and active <= set(p["drive_names"]), "adjustment_axes")
    evidence(g["measured_rad"] and None not in g["measured_rad"] and g["sample"] and g["other_hand"], "state_unknown")
    retained = set(g["contacts"])
    evidence(retained and not g["obstructed"], "contact_group_lost")
    if g["mode"] == "opposition":
        evidence("thumb" in retained and retained-{"thumb"}, "contact_group_lost")
    weak = set(g["expected_digits"])-retained
    evidence(len(weak) == 1, "single_digit_required")
    digit = next(iter(weak))
    evidence(g["digits"].get(digit) == "no_residual" and g["digit_evidence"][digit]["gap_m"] is not None,
             "insufficient_digit_evidence")
    evidence(active <= set(p["digits"][digit]), "coupled_drive_conflict")
    evidence(g["other_hand"].get("verified") is True, "other_hand_unverified")
    original = c["path"][-1]["joints_rad"]
    joints = dict(zip(p["drive_names"], original))
    expanded, _ = limits(p, joints)
    choices = []
    for name in sorted(active):
        b = bounds[name]
        evidence(b["lower_rad"] <= 0 < b["upper_rad"], "correction_limit")
        cfg = rules.get("correction", {}).get(name)
        evidence(cfg and cfg["source_ref"], "correction_unqualified")
        step = number(cfg["increment_rad"], 1e-9)
        maximum = min(b["upper_rad"], number(cfg["maximum_rad"], 0))
        if (step <= maximum and g["drives"][name]["blocked"] is False
                and 0 <= g["digit_evidence"][digit]["gap_m"] <= cfg["covered_gap_m"]):
            choices.append((step, name))
    evidence(choices, "correction_limit")
    step, name = min(choices)
    budget.require()
    revised = clone(c)
    revised.pop("v1", None)
    revised.pop("candidate_id")
    revised.update(parent_id=c["candidate_id"], source="bounded_drive_proposal", local_checked=False,
                   preview_required=True, preserved_digits=sorted(retained), changed_drive=name,
                   other_hand=clone(g["other_hand"]), correction_rad=step, grip_ref=req["grip_ref"])
    last = revised["path"][-1]
    idx = p["drive_names"].index(name)
    last["joints_rad"][idx] += step
    joints[name] += step
    evidence(joints[name] <= p["upper_rad"][idx], "correction_limit")
    post, room = limits(p, joints)
    moved = {k: v-expanded[k] for k, v in post.items() if abs(v-expanded[k]) > 1e-12}
    permitted = {name} | {k for k, spec in p["coupling"].items() if spec["joint"] == name}
    evidence(moved.keys() <= permitted and all("_"+digit+"_" in key for key in moved),
             "coupled_drive_conflict")
    # Extend the final knot for review only. The new timing invalidates all old approvals.
    last["time_s"] += max(.02, step/p["max_speed_rad_s"][idx])
    revised.update(margin_rad=min(room.values()), score=0., score_parts={})
    cid = "revision-" + digest(revised)
    revised["candidate_id"] = cid
    view.pending["candidate", cid] = revised
    return dict(candidate_id=cid, parent_id=c["candidate_id"], delta_rad={name: step},
                coupling_delta_rad=moved, preserved_digits=sorted(retained),
                unchanged_drives=sorted(set(p["drive_names"])-{name}),
                other_hand=g["other_hand"], duration_delta_s=last["time_s"]-c["path"][-1]["time_s"],
                minimum_margin_rad=min(room.values()), preview_required=True,
                requirements=["new_local_geometry", "preserve_contacts", "full_bimanual_preview",
                              "new_host_approval", "verify_readback"], evidence_refs=[req["grip_ref"]])


def evaluate_release(view, req, budget):
    g = _usable(view, req["grip_ref"])
    evidence(g["stability"] == "stable_hold", "release_unverified")
    target = view.get("target", req["target_ref"])
    bound(target["instance_id"] == g["instance_id"] and target["side"] == g["side"], "release_target")
    mode = req["release_mode"]
    evidence(target["mode"] == mode, "release_mode")
    refs = [req["grip_ref"], req["target_ref"]]
    profile = view.get("profile", g["profile_ref"])
    uncertainty = number(profile["validation"]["worst_distance_m"], 0)
    if mode == "place":
        surface = _support(view, req["support_ref"], g)
        bound(surface["surface_id"] == target["surface_id"], "support_target")
        refs.append(req["support_ref"])
        evidence(target.get("within_tolerance") is True, "placement_unverified")
    elif mode == "handover":
        _receiver(view, target.get("receiver_grip_ref"), g)
        refs.append(target["receiver_grip_ref"])
    elif mode == "articulated":
        evidence(target.get("hinge_verified") is True and target.get("self_supported") is True
                 and target.get("motion_stopped") is True, "release_unverified")
    else:
        evidence(g["mode"] == "palm" and target.get("independently_stable") is True, "release_unverified")
    path = view.get("path", req["withdrawal"])
    bound(path["side"] == g["side"] and path["candidate_id"] == g["candidate_id"] and
          path["target_ref"] == req["target_ref"] and path["grip_ref"] == req["grip_ref"], "path_binding")
    evidence(path["opening_checked"] is True and path.get("preview_ref"), "opening_unverified")
    for name, code in (("opening", "opening_blocked"), ("withdrawal", "retreat_blocked")):
        evidence(path.get(name+"_clearance_m") is not None, name+"_unchecked")
        gap, need = number(path[name+"_clearance_m"]), number(path["required_clearance_m"], 0)+uncertainty
        check(gap >= need, code, "blocked", measured=gap, limit=need, unit="m", margin=gap-need)
    evidence(path["full_preview_passed"] is True, "body_unchecked")
    return dict(release_mode=mode, eligible_for_host_review=True, physically_released=None,
                opening_clearance_m=path["opening_clearance_m"], withdrawal_clearance_m=path["withdrawal_clearance_m"],
                evidence_refs=refs+[req["withdrawal"], path["preview_ref"]],
                pending=["approved_execution", "measured_opening", "separation", "object_still_supported",
                         "withdrawal_clear", "recheck_other_hand"])


def plan_regrasp(view, req, budget):
    g = _usable(view, req["grip_ref"], allow_slip=True)
    bound(req["object_ref"] == g["object_ref"], "object_identity")
    goal = req["goal"]
    keep = set(req["preserved_contacts"])
    known = set(g["contacts"])
    evidence(keep <= known and not g["obstructed"], "contact_group_lost")
    release = known-keep
    evidence(release, "no_change_requested")
    references = [req["grip_ref"]]
    if goal["kind"] == "handover":
        _receiver(view, goal.get("receiver_grip_ref"), g)
        references.append(goal["receiver_grip_ref"])
        backing = "confirmed_receiver"
    else:
        s = _support(view, req["support_ref"], g)
        references.append(s["evidence_ref"])
        backing = "verified_support"
    other = g.get("other_hand")
    evidence(other and other.get("verified") is True, "other_hand_unverified")
    if goal.get("other_grip_ref"):
        partner = _usable(view, goal["other_grip_ref"])
        bound(partner["side"] != g["side"] and other.get("grip_ref") == goal["other_grip_ref"])
        evidence(partner["stability"] == "stable_hold", "other_hand_unverified")
        references.append(goal["other_grip_ref"])
    if g["stability"].startswith("slip"):
        return dict(kind="review_support", support=backing, steps=[], evidence_refs=references,
                    missing=["stable_supported_state"], preview_required=True)
    evidence(g["stability"] == "stable_hold", "state_unknown")
    target = set(goal.get("target_digits", sorted(release)))
    check(target and not keep.intersection(target), "preserved_contact_changed")
    rotation = None
    if goal["kind"] == "turn":
        evidence(goal.get("wrist_ref") and goal.get("rotation_rad") and goal.get("other_grip_ref"),
                 "wrist_or_partner_unverified")
        wrist = view.get("wrist", goal["wrist_ref"])
        bound(wrist["grip_ref"] == req["grip_ref"] and wrist["side"] == g["side"])
        room = number(wrist["positive_rad"] if goal["rotation_rad"] > 0 else wrist["negative_rad"], 0)
        amount = min(room, abs(goal["rotation_rad"]))
        evidence(amount > 0, "wrist_limit")
        rotation = dict(requested_rad=goal["rotation_rad"], available_rad=room,
                        proposed_rad=amount if goal["rotation_rad"] > 0 else -amount,
                        requires_another_review=amount < abs(goal["rotation_rad"]))
        references.append(goal["wrist_ref"])
    steps = []
    for name, pre, done in (
            ("review", [backing, "known_terminal_state"], ["measure_preserved_contacts", "opposite_verified"]),
            ("unload_subset", ["new_preview", "new_approval", backing], ["preserved_contacts_verified", "subset_clear"]),
            ("reposition", ["observed_clearance", "new_observation_and_binding"], ["wrist_in_range", "no_collision"]),
            ("recontact", ["fresh_candidates", "new_full_preview", "new_approval"], ["new_grasp_epoch", "measured_group"]),
            ("verify", ["group_and_support_confirmed"], ["object_follows", "other_hand_verified", "new_task_decision"])):
        steps.append(dict(step=name, preconditions=pre, completion=done,
                          on_failure="stop_and_reconcile", motion_authorized=False))
    return dict(kind=goal["kind"], steps=steps, support=backing, rotation=rotation,
                preserved_contacts=sorted(keep), proposed_unload=sorted(release), proposed_contacts=sorted(target),
                preview_required=True, other_hand=other, evidence_refs=references)
