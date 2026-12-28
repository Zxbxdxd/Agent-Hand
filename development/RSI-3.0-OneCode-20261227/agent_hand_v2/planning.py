"""Constrained continuation screening. Body motion is exclusively checked by the original host."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .candidates import current
from .common import Decline, bound, check, digest, inv, number, pose, rigid, twist, unit, vec
from .feedback import HOLD
from .preview import BASE, check_row, intent_digest, preview_key
from .reach import RevoluteReach, horizontal_bound

RANKING = "agent-hand/2-local-ranking/1"


def phase_requirements(step, other):
    needed = set(BASE)
    if other["role"] != "free":
        needed.update(("other_hand", "joint_pair"))
    if other["role"] in ("hold", "carry", "stabilize"):
        needed.add("held_object")
    phase = step["phase"]
    if phase in ("pull", "rotate", "push", "insert", "carry", "lift", "place"):
        needed.update(("wrist", "object_sweep", "orientation"))
    if other.get("keep_upright"):
        needed.add("orientation")
    if phase in ("place", "transfer"):
        needed.add("support")
    if phase == "release":
        needed.update(("opening", "release"))
    if phase == "withdraw":
        needed.add("withdraw")
    return needed


def arc_clearance(axis, rad, held, clearance, budget, intervals=None):
    """Sphere versus moving CAD box. Between-knot distance uses the arc's Lipschitz bound.

    Bounding volumes are conservative. Overlap is a clearance failure, never proof of force.
    Only certifies these supplied shapes with the other object fixed in the reference frame.
    """
    box, p, u = axis["box"], vec(axis["pivot_m"]), unit(axis["direction"])
    t = pose(box["frame_T_box"])
    h = vec(box["half_m"])
    check(np.all(h > 0), "box_dimensions")
    x, radius = vec(held["center_m"]), number(held["radius_m"], 0)
    error = number(axis["error_m"], 0) + number(held["error_m"], 0)
    total = number(clearance, 0) + error
    # Transform the stationary centre by the inverse rotation. Its path length bounds
    # the change in signed point-to-box distance, even across an edge or a corner.
    v = x-p
    v_axial = u * (u @ v)
    v_radial = v-v_axial
    speed = float(np.linalg.norm(v_radial))
    check(0 < abs(rad) <= 8*np.pi and (intervals is None or 1 <= intervals <= 4096), "arc_extent")
    count = intervals or min(4096, max(16, int(np.ceil(abs(rad)*speed/.0015))))
    budget.require()
    a = np.linspace(0, rad, count+1)
    centres = p+v_axial + np.cos(a)[:, None]*v_radial - np.sin(a)[:, None]*np.cross(u, v)
    q = np.abs((centres-t[:3, 3]) @ t[:3, :3])-h
    gaps = np.linalg.norm(np.maximum(q, 0), axis=1)+np.minimum(0., np.max(q, axis=1))-radius
    min_i = int(np.argmin(gaps))
    first = np.flatnonzero(gaps < total)
    bound_m = speed*abs(rad)/(2*count)
    status = "fail" if len(first) else "pass" if gaps[min_i]-bound_m >= total else "unknown"
    i = int(first[0]) if len(first) else min_i
    return dict(status=status, gap_m=float(gaps[i]), required_m=total, at_rotation_rad=float(a[i]),
                interval=[float(a[max(i-1, 0)]), float(a[i])], minimum_m=float(gaps[min_i]),
                between_sample_bound_m=bound_m, samples=count+1)


def trajectory(view, c, steps):
    """Object movement hypotheses for the host. No implicit wrist or S0 joint commands."""
    obj = view.object(c["object_ref"], side=c["side"])
    world = pose(obj["world_T_object"])
    gr = [p for p in c["path"] if p["stage"] == "grasp"][-1]
    palm = world @ rigid(gr["xyz_m"], gr["orientation_xyzw"])
    for i, step in enumerate(steps):
        bound(step.get("side", c["side"]) == c["side"], "phase_side")
        if "object_ref" in step:
            bound(step["object_ref"] == c["object_ref"], "phase_object")
        axis = None
        if "axis_ref" in step:
            axis = view.get("axis", step["axis_ref"])
            bound(axis["object_ref"] == c["object_ref"] and axis["instance_id"] == c["instance_id"],
                  "axis_identity")
            check(axis["frame"] in ("object", "world"), "axis_frame")
            ref = world if axis["frame"] == "object" else np.eye(4)
            transform = ref @ twist(axis["direction"], axis["pivot_m"], step["rotation_rad"]) @ inv(ref)
            world, palm = transform @ world, transform @ palm
        elif "direction" in step:
            ref = {"world": np.eye(4), "object": world, "palm": palm}[step["frame"]]
            displacement = ref[:3, :3] @ unit(step["direction"])*step["distance_m"]
            palm[:3, 3] += displacement
            if step["phase"] not in ("approach", "withdraw", "release"):
                world[:3, 3] += displacement
        elif "path_ref" in step:
            path = view.get("path", step["path_ref"])
            bound(path["candidate_id"] == c["candidate_id"] and path["side"] == c["side"], "path_binding")
            palm = pose(path["end_world_T_palm"])
            if "end_world_T_object" in path:
                world = pose(path["end_world_T_object"])
        yield i, step, world, palm, axis


def _result(rows, required, *, scoped=False):
    if scoped:
        rows = [r for r in rows if r["domain"] in required]
    signals = {r["domain"] for r in rows if r["status"] == "pass"}
    absent = required-signals
    if any(r["status"] == "fail" for r in rows):
        return "fail", sorted(absent-{r["domain"] for r in rows if r["status"] == "fail"})
    if absent or any(r["status"] == "unknown" for r in rows):
        return "unknown", sorted(absent | {r["domain"] for r in rows if r["status"] == "unknown"})
    return "pass", []


def _combine(states):
    return ("fail" if "fail" in states else "unknown" if not states or "unknown" in states
            else "pass" if "pass" in states else "not_applicable")


def _partner(view, other, side, i):
    if other["role"] == "free":
        return None, None
    if other["role"] == "support":
        support = view.get("support", other.get("support_ref"), optional=True)
        ok = support and support["registered"] is True and support["side"] == side
        return check_row("support", "pass" if ok else "unknown", side=side, source="registered_surface",
                         segment=i, reason=None if ok else "support_unregistered"), None
    if other["role"] not in ("hold", "carry", "stabilize"):
        return None, None
    ref = other.get("grip_ref")
    rec = view.get("grip", ref, optional=True)
    if rec:
        bound(rec["side"] == side, "other_side")
    ok = (rec and rec["grip"] in HOLD and rec["stability"] == "stable_hold" and
          rec["object_following"] is True and not rec["conflict"])
    return check_row("other_hand", "pass" if ok else "unknown", side=side, source="grip_evidence",
                     reason=None if ok else "other_hand_unverified", segment=i,
                     evidence_refs=[ref] if ref else []), rec


def evaluate_grasp(view, req, budget):
    c = current(view, req["candidate_id"])
    side, steps, constraints = c["side"], req["continuation"], req["constraints"]
    opposite = "right" if side == "left" else "left"
    other = constraints[opposite]
    check(constraints[side]["role"] != "free", "active_hand_required")
    key = preview_key(view, req)
    preview = view.get("preview", key, optional=True)
    if preview:
        bound(preview["candidate_id"] == c["candidate_id"] and
              preview["intent_sha256"] == intent_digest(req) and
              preview["evaluated_state"] == view.binding.key(), "preview_binding")
    items, failures, skipped = [], [], []
    margins = {}
    body_checks, partner_checks = [], []
    release, approach = [], []
    reach_hints = []
    arm = view.get("arm_geometry", side, optional=True)
    local = "pass" if c.get("local_checked") else "unknown"
    if not all(k in constraints for k in ("forbidden_contacts", "preserved_contacts")):
        local = "unknown"
    for i, step, world, palm, axis in trajectory(view, c, steps):
        if budget.remaining() <= 0:
            skipped.extend(x["phase"] for x in steps[i:])
            break
        phase = step["phase"]
        required = phase_requirements(step, other)
        rows = [x for x in (preview or {}).get("checks", []) if x["segment_index"] == i]
        # Unilateral measurements cannot certify a coupled path. A negative witness
        # on either side must still be preserved.
        bilateral = {"arms", "body", "self_collision", "joint_pair", "support_geometry"}
        if other["role"] != "free":
            bilateral |= {"environment","visibility","held_object"}
        rows = [dict(x, status="unknown", reason="wrong_check_side")
                if x["status"] == "pass" and x["side"] != "both"
                and (x["domain"] in bilateral or
                    (x["domain"] == "other_hand" and x["side"] != opposite) or
                    (x["domain"] not in {"other_hand","held_object"} and x["side"] != side))
                else x for x in rows]
        # An observed hold is additional evidence, not a replacement for predicted clearance.
        body_status, absent = _result(rows, required)
        body_checks.append(body_status)
        if (phase in ("pull","push","lift","carry","rotate","insert","place","withdraw") and
                not ({"direction","axis_ref","path_ref"} & step.keys())):
            rows.append(check_row("hand_path","unknown",side=side,source="intent",segment=i,
                                  reason="motion_not_specified"))
        partner, grip = _partner(view, other, opposite, i)
        if partner:
            rows.append(partner)
        if "support_ref" in step:
            support = view.get("support", step["support_ref"], optional=True)
            if not support or not support["registered"] or support["target_id"] != c["object_ref"]["object_id"]:
                rows.append(check_row("support", "unknown", side=side, source="registered_surface",
                                      segment=i, reason="support_unregistered"))
        elif phase in ("place", "transfer"):
            rows.append(check_row("support", "unknown", side=side, source="registered_surface",
                                  segment=i, reason="support_unregistered"))
        if other.get("keep_upright") and other["role"] in ("hold","carry","stabilize"):
            # A general orientation verdict on the active wrist is not a held-object verdict.
            if not any(x["domain"] == "orientation" and x["status"] == "pass"
                       and x["side"] in ("both",opposite) for x in rows):
                rows.append(check_row("orientation", "unknown", side=opposite, source="held_orientation",
                                      segment=i, reason="held_orientation_unchecked"))
        tilt_limit = constraints[side].get("max_tilt_rad", constraints.get("max_tilt_rad"))
        if constraints[side].get("keep_upright") and tilt_limit is None:
            rows.append(check_row("orientation", "unknown", side=side, source="object_axis", segment=i,
                                  reason="upright_tolerance_missing"))
        if tilt_limit is not None:
            tilt = float(np.arccos(np.clip(world[2, 2], -1., 1.)))
            rows.append(check_row("orientation", "pass" if tilt <= tilt_limit else "fail",
                                  side=side, source="object_axis", segment=i, reason="tilt_limit",
                                  measured=tilt, limit=tilt_limit, unit="rad", direction="maximum"))
        if axis and arm:
            bound(arm["side"] == side and arm["frame_id"] == view.binding.frame and
                  arm["profile_ref"] == c["profile_ref"] and arm["source"] == "measured_fk",
                  "arm_reference")
            base = world if axis["frame"] == "object" else np.eye(4)
            direction = (base[:3, :3] @ unit(axis["direction"])).tolist()
            pivot = (base[:3, :3] @ vec(axis["pivot_m"]) + base[:3, 3]).tolist()
            start = twist(direction, pivot, -step["rotation_rad"]) @ palm
            wrist = start @ inv(pose(arm["wrist_T_palm"]))
            arc = RevoluteReach(shoulder_m=arm["shoulder_m"], wrist_m=wrist[:3, 3].tolist(),
                    axis=direction, pivot_m=pivot, signed_rad=step["rotation_rad"],
                    reach_m=arm["upper_m"]+arm["fore_m"])
            reach_hints.append(dict(segment_index=i, side=side, fixed_shoulder=arc.current(),
                                    horizontal=horizontal_bound([arc], budget)))
        if axis and axis.get("box") and grip:
            hull = view.get("hull", other["grip_ref"], optional=True)
            if hull and hull.get("stationary") and hull["frame"] == axis["frame"]:
                bound(hull["instance_id"] == grip["instance_id"] and hull["side"] == opposite)
                sweep = arc_clearance(axis, step["rotation_rad"], hull, constraints.get("clearance_m", 0), budget)
                rows.append(check_row("held_object", sweep["status"], source="registered_arc_envelope",
                            side=opposite, segment=i, reason="held_object_conflict" if sweep["status"] == "fail"
                            else "arc_coverage" if sweep["status"] == "unknown" else None, obstacle=hull["name"],
                            measured=sweep["gap_m"], limit=sweep["required_m"], direction="minimum",
                            unit="m", at_rotation_rad=sweep["at_rotation_rad"], interval=sweep["interval"]))
            else:
                rows.append(check_row("held_object", "unknown", side=opposite, segment=i,
                                      source="registered_arc_envelope", reason="held_path_missing"))
        status, missing = _result(rows, required)
        if absent and status == "pass":
            status = "unknown"
        missing = sorted(set(missing) | set(absent))
        for row in rows:
            if row["margin"] is not None:
                k = row["domain"]+"_"+row["unit"]
                margins[k] = min(margins.get(k, float("inf")), row["margin"])
            if row["status"] == "fail":
                failures.append(dict(row, phase=phase, candidate_id=c["candidate_id"]))
        if phase in ("release", "withdraw"):
            release.append(status)
        if other["role"] != "free":
            partner_checks.append(_result(rows, required & {"other_hand", "held_object"}, scoped=True)[0])
        approach.append(_result(rows, {"approach"}, scoped=True)[0])
        items.append(dict(phase=phase, segment_index=i, status=status, missing=missing,
                          world_T_palm_hypothesis=palm.tolist(), checks=rows))
        if status == "fail":
            skipped.extend(x["phase"] for x in steps[i+1:])
            break
    failures.sort(key=lambda x: (x["segment_index"], abs(x.get("at_rotation_rad") or 0)
                                if "at_rotation_rad" in x else float("inf")))
    continuation = _combine([r["status"] for r in items]+(["unknown"] if skipped else []))
    unchecked_release = any(name in ("release", "withdraw") for name in skipped)
    scope = dict(local_contact=local, approach=_combine(approach), continuation=continuation,
                 other_hand=_combine(partner_checks) if other["role"] != "free" else "not_applicable",
                 body_preview=_combine(body_checks + (["unknown"] if skipped else [])),
                 release="unknown" if unchecked_release else _combine(release) if release else "not_applicable")
    reasons = {}
    if other["role"] == "free":
        reasons["other_hand"] = "no_assigned_load_or_support"
    if scope["release"] == "not_applicable":
        reasons["release"] = "not_requested"
    decision = _combine(list(scope.values()))
    improvement = ("evaluate_other_candidate", "change_approach_direction") if failures else (
                  ("request_full_preview",) if decision == "unknown" else ("review_host_preview",))
    if decision != "pass" and any(r["fixed_shoulder"]["margin_m"] < 0 for r in reach_hints):
        improvement = ("review_measured_stance", *improvement)
    return dict(candidate_id=c["candidate_id"], reach_hints=reach_hints, feasibility=dict(scope, overall=decision,
                first_failure=failures[0] if failures else None, unchecked=skipped, not_applicable=reasons),
                failures=failures, stages=items, missing=sorted({k for r in items for k in r["missing"]} |
                ({"contact_policy_or_recheck"} if local == "unknown" else set())),
                minimum_margins=margins, full_previews=int(preview is not None),
                preview_ref=key if preview else None, suggestions=list(improvement), unchecked=skipped,
                ranking=score(c), search_complete=not skipped)


def score(c):
    terms = {}
    for key, value, scale, weight, source in (
            ("local", c["score"], 1., 1., "b74.rank_score"),
            ("margin", c["margin_rad"], .1, .2, "minimum_drive_and_coupling_margin_rad")):
        terms[key] = dict(raw=value, scale=scale, normalization="raw / scale", weight=weight,
                          source=source, contribution=value/scale*weight)
    return dict(version=RANKING, terms=terms, total=sum(item["contribution"] for item in terms.values()))


def rank_batch(view, requests, budget, *, preview_slots=1):
    """Only compare like intents in this session. Never rank unknown as fully checked."""
    check(requests, "empty_batch")
    first = current(view, requests[0]["candidate_id"])
    group = digest([requests[0]["continuation"], requests[0]["constraints"]])
    accepted, partial, rejected, untried = [], [], [], []
    from .screening import queue
    reasons = Counter()
    entries = []
    seen = set()
    for i, req in enumerate(requests):
        check(digest([req["continuation"], req["constraints"]]) == group, "incomparable_intents")
        if budget.remaining() <= 0:
            untried = [r["candidate_id"] for r in requests[i:]]
            break
        if req["candidate_id"] in seen:
            continue
        seen.add(req["candidate_id"])
        candidate = current(view, req["candidate_id"])
        bound((candidate["side"],candidate["instance_id"]) == (first["side"],first["instance_id"]),
              "incomparable_candidates")
        try:
            row = evaluate_grasp(view, req, budget)
        except Decline as exc:
            if exc.status != "budget_exhausted":
                raise
            untried = [r["candidate_id"] for r in requests[i:]]
            break
        status = row["feasibility"]["overall"]
        path = candidate["path"]
        vector = vec(path[0]["xyz_m"])-vec(path[-1]["xyz_m"])
        dominant = int(np.argmax(np.abs(vector)))
        axis = "static" if abs(vector[dominant]) < 1e-8 else ("xyz"[dominant]+("+" if vector[dominant]>0 else "-"))
        entries.append(dict(id=candidate["candidate_id"], family=candidate["grasp_type"], entry_axis=axis,
                       profile=RANKING, intent=group, previewed=bool(row["preview_ref"]),
                       hard="fail" if status=="fail" else row["feasibility"]["local_contact"],
                       requires_shoulder_review=any(h["fixed_shoulder"]["margin_m"]<0 for h in row["reach_hints"]),
                       score=row["ranking"]["total"]))
        if status == "fail":
            rejected.append(row)
            reasons.update([x["reason"] for x in row["failures"]])
        elif status == "pass":
            accepted.append(row)
        else:
            partial.append(row)
    def ordered(rows):
        return [r["candidate_id"] for r in sorted(rows, key=lambda a: (-a["ranking"]["total"], a["candidate_id"]))]
    advice = queue(entries, slots=preview_slots, profile=RANKING, intent=group)
    return dict(review_queue=advice, rank=ordered(accepted), needs_preview=ordered(partial), rejected=ordered(rejected),
                unsearched=untried, reasons=dict(reasons), evaluated=len(accepted)+len(partial)+len(rejected),
                full_previews=sum(r["full_previews"] for r in accepted+partial+rejected),
                search_complete=not untried, motion_authorized=False, **budget.receipt())
