"""Measured evidence, with source-time alignment. No loop, writes, force inference or polling."""
from __future__ import annotations

import numpy as np

from . import DIGITS
from .calibration import validate_profile
from .common import Decline, angle, bound, check, digest, evidence, finite, inv, number, pose, vec

PHASE = {"open", "approaching", "closing", "holding", "releasing", "released", "unknown"}
HOLD = {"grasp_established", "load_verified"}
UNSAFE = {"unknown", "failed", "disconnected", "protection", "control_lost", "transport_lost"}


def _ordered(window, p):
    """Require all metadata even when encoder components are unavailable."""
    rows = window["samples"]
    evidence(0 < len(rows) <= 512, "encoder_missing")
    scale = window["sync"]
    check(all(type(scale[k]) is int and scale[k] >= 0 for k in
              ("max_age_ns", "max_pair_skew_ns", "max_gap_ns")), "sync_parameters")
    last = None
    gaps = []
    for row in rows:
        bound(row["side"] == p["side"] == window["side"] and
              row["hand_profile_ref"] == window["hand_profile_ref"] and
              row["grasp_epoch"] == window["grasp_epoch"], "feedback_identity")
        bound(row["drive_names"] == p["drive_names"], "drive_order")
        evidence(row["source_clock"] == window["source_clock"] and row["source"] == window["source"],
                 "clock_mismatch")
        check(all(type(row[k]) is int and 0 <= row[k] < 2**62 for k in
                  ("sample_seq", "source_ns", "paired_ns", "received_ns")), "invalid_clock")
        evidence(0 <= row["received_ns"] - row["paired_ns"] <= scale["max_age_ns"], "stale_feedback")
        if last:
            evidence(row["sample_seq"] != last["sample_seq"] and row["source_ns"] != last["source_ns"],
                     "duplicate_feedback")
            evidence(all(row[k] > last[k] for k in ("source_ns", "paired_ns", "sample_seq")),
                     "out_of_order_feedback")
            if (row["sample_seq"] != last["sample_seq"]+1
                    or row["paired_ns"]-last["paired_ns"] > scale["max_gap_ns"]):
                gaps.append([last["sample_seq"], row["sample_seq"]])
        last = row
    evidence(0 <= window["now_ns"]-last["received_ns"] <= scale["max_age_ns"], "stale_feedback")
    return rows, gaps


def validate_rules(r, p, window, profile_digest):
    """No default threshold. Profile + grasp type + validated operating conditions must match."""
    evidence(r is not None and r.get("validation_ref") and r.get("profile_sha256") == profile_digest
             and r.get("grasp_type") == window["grasp_type"] and r.get("side") == window["side"],
             "thresholds_unavailable")
    for key in ("min_window_ns", "min_contact_ns", "max_pose_gap_ns", "gap_m", "limit_rad",
                "drift_m", "drift_rad", "min_move_m", "min_move_rad", "slip_duration_ns"):
        number(r[key], 0)
    check(r["min_window_ns"] > 0 and r["min_contact_ns"] > 0 and r["max_pose_gap_ns"] > 0 and
          r["min_move_m"] > 0 and r["min_move_rad"] > 0 and r["slip_duration_ns"] > 0, "threshold_range")
    on, off = vec(r["enter_rad"], 6), vec(r["exit_rad"], 6)
    check(np.all(on > off) and np.all(off >= 0), "hysteresis_thresholds")
    for key in ("opening", "closing"):
        evidence(np.all(on > np.asarray(p["dynamic"][key]["noise_rad"])), "baseline_noise")
    return r


def _drive_span(profile):
    """Intersect active travel with the inverse limits of each coupled joint."""
    low, high = list(profile["lower_rad"]), list(profile["upper_rad"])
    for name, relation in profile["coupling"].items():
        i = profile["drive_names"].index(relation["joint"])
        a, b = relation["multiplier"], relation["offset"]
        check(finite(a) and a != 0 and finite(b), "passive_mapping")
        edges = [(v-b)/a for v in profile["joint_limits"][name]]
        low[i] = max(low[i], min(edges))
        high[i] = min(high[i], max(edges))
    check(all(lo < hi for lo, hi in zip(low, high)), "invalid_span")
    return np.asarray(low), np.asarray(high)


def _digits(rows, w, p, rules, missing, budget):
    """One matrix pass over measured history. Never accumulate or filter object poses."""
    seq, refs, submitted = None, set(), {}
    valid_rows = []
    last_unknown = -1
    for j, row in enumerate(rows):
        if j % 16 == 0:
            budget.require()
        q = row.get("measured_rad")
        cmd = w["commands"].get(row.get("command_ref"))
        if q is None or row.get("validity") != "valid":
            missing.add("encoder_missing")
            last_unknown = j
            continue
        check(isinstance(q, list) and len(q) == 6 and all(x is None or finite(x) for x in q),
              "encoder_value")
        if (not cmd or cmd.get("write") != "confirmed" or cmd.get("submitted") is not True
                or cmd.get("delivered") is not True):
            missing.add("write_unconfirmed")
            last_unknown = j
            continue
        bound(cmd["side"] == row["side"] and cmd["drive_names"] == p["drive_names"]
              and cmd["grasp_epoch"] == row["grasp_epoch"], "command_identity")
        evidence(type(cmd["submit_seq"]) is int and cmd["submit_seq"] >= 0 and
                 cmd["clock"] == w["sync"]["paired_clock"] and type(cmd["sent_ns"]) is int and
                 0 <= cmd["sent_ns"] < 2**62, "clock_mismatch")
        evidence(seq is None or cmd["submit_seq"] >= seq, "out_of_order_submission")
        seq = cmd["submit_seq"]
        evidence(submitted.setdefault(seq, cmd) == cmd, "conflicting_submission")
        refs.add(row["command_ref"])
        check(cmd["direction"] in ("closing", "opening"), "direction")
        for key in ("sent_rad", "speed_rad_s"):
            check(len(cmd[key]) == 6 and all(finite(x) for x in cmd[key]), "invalid_vector")
        valid_rows.append((j, q, cmd, row["paired_ns"]))
    if last_unknown == len(rows)-1:
        return {}, {}, {}, None, []
    # A missing sample breaks hysteresis. Only the contiguous suffix can support a duration.
    active = [r for r in valid_rows if r[0] > last_unknown]
    measured = np.asarray([r[1] for r in active], dtype=float)
    sent = np.asarray([r[2]["sent_rad"] for r in active], dtype=float)
    speed = np.asarray([r[2]["speed_rad_s"] for r in active], dtype=float)
    dt = np.asarray([r[3]-r[2]["sent_ns"] for r in active], dtype=np.int64)[:, None]
    base = [p["dynamic"][r[2]["direction"]] for r in active]
    closing = np.array([r[2]["direction"] == "closing" for r in active])[:, None]
    low, high = _drive_span(p)
    check(np.all((sent >= low-1e-8) & (sent <= high+1e-8)), "drive_limit")
    available = np.isfinite(measured)
    margin = np.minimum(measured-low, high-measured)
    skew = dt - np.asarray([b["delay_ns"] for b in base], dtype=np.int64)
    valid = (available & (margin > rules["limit_rad"]) & (dt >= 0)
             & (np.abs(skew) <= w["sync"]["max_pair_skew_ns"])
             & (speed >= [b["speed_min"] for b in base]) & (speed <= [b["speed_max"] for b in base]))
    residual = sent - measured - [b["baseline_rad"] for b in base]
    indices = np.arange(len(active))[:, None]
    reset = (~valid | ~closing | (residual <= rules["exit_rad"]))
    last_off = np.where(reset, indices, -1).max(axis=0)
    # The first crossing after the most recent exit is the onset of the current episode.
    on = valid & closing & (residual > rules["enter_rad"]) & (indices > last_off)
    start_idx = np.where(on, indices, len(active)).min(axis=0)
    end = active[-1][3]
    axes = {}
    for i, name in enumerate(p["drive_names"]):
        duration = end-active[start_idx[i]][3] if start_idx[i] < len(active) else 0
        ok = bool(valid[-1, i])
        if not ok:
            reason = ("encoder_missing" if not available[-1, i] else
                      "joint_limit" if margin[-1, i] <= rules["limit_rad"] else
                      "delay_mismatch" if dt[-1, 0] < 0 or abs(skew[-1, i]) > w["sync"]["max_pair_skew_ns"]
                      else "speed_uncovered")
            missing.add(reason+":"+name)
        axes[name] = dict(residual_rad=float(residual[-1, i]) if ok else None,
                          blocked=bool(duration >= rules["min_contact_ns"]) if ok else None,
                          paired_error_ns=int(skew[-1, i]),
                          margin_rad=float(margin[-1, i]) if available[-1, i] else None, valid_ns=duration)
    digits, reasons = {}, {}
    for digit, group in p["digits"].items():
        values = [axes[name]["blocked"] for name in group]
        gap = w.get("digit_gaps_m", {}).get(digit)
        near = finite(gap) and abs(gap) <= rules["gap_m"]
        expected = digit in w["expected_digits"]
        if True in values and expected and near:
            digits[digit] = "contact_likely"
        elif True in values:
            digits[digit] = "obstructed"
        elif None in values:
            digits[digit] = "unknown"
        else:
            digits[digit] = "no_residual"
        reasons[digit] = dict(drives=group, gap_m=gap, expected=expected)
    return digits, reasons, axes, seq, sorted(refs)


def _sample_pose(w, row, obj):
    if (not obj or not w.get("palm_fk") or w.get("fk_source") != "measured"
            or obj.get("hand_frames", {}).get(w["side"]) != obj["frame_id"]):
        return None
    evidence(w["palm_clock"] == w["sync"]["paired_clock"] == obj["clock"], "clock_mismatch")
    for stamp in (row["paired_ns"], obj["frame_ns"]):
        evidence(abs(w["palm_ns"] - stamp) <= w["sync"]["max_pair_skew_ns"], "pose_skew")
    bound(w["instance_id"] == obj["instance_id"] and w["frame_id"] == obj["frame_id"],
          "object_identity")
    palm, target = pose(w["palm_fk"]), pose(obj["world_T_object"])
    return dict(palm=palm.tolist(), target=target.tolist(), relative=(inv(palm) @ target).tolist(),
                t_ns=w["palm_ns"], frame_id=obj["frame_id"], state=w["state"],
                clock=obj["clock"], source=w["source"], source_clock=w["source_clock"],
                instance_id=obj["instance_id"], cad_sha256=obj["cad_sha256"], side=w["side"],
                epoch=w["grasp_epoch"], motion=w["relative_mode"], phase=w["phase"],
                position_error_m=number(w["position_error_m"], 0)+number(obj["position_error_m"], 0),
                angle_error_rad=number(w["angle_error_rad"], 0)+number(obj["angle_error_rad"], 0),
                rotation_observable=obj["rotation_observable"] is True)


def compare(samples, rules):
    """Relative change in the palm frame. No averaging of observations or cross-frame pose repair."""
    evidence(len(samples) >= 2, "insufficient_history")
    evidence(all(samples), "object_untracked")
    a = samples[0]
    keys = ("instance_id", "cad_sha256", "side", "epoch")
    bound(all(all(s[k] == a[k] for k in keys) for s in samples), "grasp_epoch_or_instance")
    evidence(all(s["clock"] == a["clock"] and s["source_clock"] == a["source_clock"] and
                 s["source"] == a["source"] for s in samples), "clock_mismatch")
    evidence(all(s["motion"] == "fixed" and s["phase"] in ("closing", "holding") for s in samples),
             "relative_motion_not_fixed")
    evidence(len({s["frame_id"] for s in samples}) == len(samples), "duplicate_exposure")
    distance, turn, times = [], [], []
    previous, breach = a, None
    initial = pose(a["relative"])
    first_excess = None
    ambiguous = False
    for i, b in enumerate(samples[1:], 1):
        bound(b["state"] > previous["state"], "duplicate_exposure")
        elapsed = b["t_ns"]-previous["t_ns"]
        evidence(0 < elapsed <= rules["max_pose_gap_ns"], "pose_gap")
        delta = pose(b["relative"])[:3, 3] - initial[:3, 3]
        observable = a["rotation_observable"] and b["rotation_observable"]
        d = float(np.linalg.norm(delta))
        r = angle(inv(initial) @ pose(b["relative"])) if observable else None
        error_m = b["position_error_m"] + a["position_error_m"]
        error_rad = b["angle_error_rad"] + a["angle_error_rad"]
        tol_m = rules["drift_m"] + error_m
        tol_rad = rules["drift_rad"] + error_rad
        over = d > tol_m or (r is not None and r > tol_rad)
        # A confidence interval straddling the tolerance is neither a proven
        # slip nor a stable hold, even when the centre estimate barely moves.
        if not over and (d + error_m > rules["drift_m"] or
                         (r is not None and r + error_rad > rules["drift_rad"])):
            ambiguous = True
        if over and breach is None:
            breach = b["t_ns"]
            if first_excess is None:
                first_excess = i
        if not over:
            breach = None
        distance.append(d)
        turn.append(r)
        times.append(b["t_ns"])
        previous = b
    span = b["t_ns"] - a["t_ns"]
    palm_motion = inv(pose(a["palm"])) @ pose(b["palm"])
    object_motion = inv(pose(a["target"])) @ pose(b["target"])
    moving = (np.linalg.norm(palm_motion[:3, 3]) > max(tol_m, rules["min_move_m"]) or
              (observable and angle(palm_motion) > max(tol_rad, rules["min_move_rad"])))
    moved = (np.linalg.norm(object_motion[:3, 3]) > rules["min_move_m"] or
             (observable and angle(object_motion) > rules["min_move_rad"]))
    status = "unknown"
    unknown = []
    if None in turn:
        unknown.append("rotation")
    if ambiguous:
        unknown.append("uncertainty_overlaps_tolerance")
    if breach is not None:
        status = "slipping" if times[-1]-breach >= rules["slip_duration_ns"] else "slip_suspected"
    elif first_excess is None and not unknown and span >= rules["min_window_ns"]:
        status = "stable_hold"
    elif first_excess is not None:
        unknown.append("intermittent_drift")
    else:
        unknown.append("observation_window")
    follows = None
    if moving and not unknown:
        follows = bool(moved and first_excess is None)
    if moving and not moved and breach is not None and not ambiguous:
        follows = False
    return dict(stability=status, span_ns=span, translation_m=d, rotation_rad=r,
                peak_translation_m=max(distance), peak_rotation_rad=max(turn) if None not in turn else None,
                delta_palm_m=delta.tolist(), translation_limit_m=tol_m, rotation_limit_rad=tol_rad,
                object_following=follows, first_excess=first_excess, unobservable=unknown,
                detection_span_ns=None if breach is None else times[-1]-breach,
                measured_lift_m=float(pose(b["target"])[2, 3] - pose(a["target"])[2, 3]))

def _force(w, p, last):
    f = w.get("tactile")
    if not f or f.get("valid") is not True:
        return None
    calibration = p.get("tactile")
    if not calibration or calibration["calibration_sha256"] != f["calibration_sha256"]:
        return None
    bound(f["side"] == w["side"] and f["device_id"] == p["device_id"], "tactile_identity")
    if (f["clock"] != w["sync"]["paired_clock"] or
            abs(f["paired_ns"] - last["paired_ns"]) > w["sync"]["max_pair_skew_ns"] or
            not calibration["start_ns"] <= w["now_ns"] < calibration["end_ns"]):
        return None
    return number(f["force_N"], 0, calibration["max_N"])


def inspect_grip(view, req, budget):
    w = view.get("feedback", req["feedback_ref"])
    objref = req["object_ref"]
    side = req["side"]
    bound(w["side"] == side and w["object_ref"] == objref and
          w["frame_id"] == view.binding.frame and w["state"] == view.binding.state and
          objref["observation_id"] == view.binding.observation, "feedback_identity")
    profile = view.get("profile", w["hand_profile_ref"])
    bound(profile["side"] == side and req["baseline_ref"] == w["baseline_ref"], "baseline_identity")
    evidence(req["baseline_ref"] is not None and profile["qualified"], "baseline_invalid")
    pin = validate_profile(profile, w["device"], w["now_ns"], domain=w["domain"])
    rules = validate_rules(view.get("rules", req["baseline_ref"]), profile, w, pin)
    check(w["phase"] in PHASE and w["grasp_epoch"], "invalid_phase")
    rows, gaps = _ordered(w, profile)
    evidence(w["dispatch"] == "confirmed" and w["terminal_known"] is True and not w.get("fault"),
             "unknown_dispatch" if not w.get("fault") else "control_fault")
    last = rows[-1]
    view.until(w["sync"]["paired_clock"], min(profile["valid_until_ns"]-1,
               last["paired_ns"]+w["sync"]["max_age_ns"]))
    if gaps:
        raise Decline("feedback_gap", "insufficient_evidence", gaps=gaps, missing=["continuous_feedback"])
    budget.require()
    missing = set()
    digits, links, axes, seq, refs = _digits(rows, w, profile, rules, missing, budget)
    measured_force = _force(w, profile, last)
    obj = view.get("object", objref["object_id"], optional=True)
    if obj:
        bound(objref["region"] in obj["regions"] and w["instance_id"] == obj["instance_id"],
              "object_identity")
    sample = _sample_pose(w, last, obj)
    if not sample:
        # Residual without an observed gap cannot identify the object.
        for k, value in digits.items():
            if value == "contact_likely":
                digits[k] = "obstructed"
    check(len(w.get("history", [])) <= 63, "history_limit")
    past = [view.get("grip", ref, history=True) for ref in w.get("history", [])]
    for previous in past:
        bound(previous["side"] == side and previous["instance_id"] == w["instance_id"] and
              previous["grasp_epoch"] == w["grasp_epoch"] and previous["baseline_ref"] == req["baseline_ref"]
              and previous["candidate_id"] == w["candidate_id"], "grasp_epoch_or_instance")
    motion = dict(stability="unknown", object_following=None)
    if not sample:
        missing.add("comparable_object_pose")
    if past and sample:
        try:
            motion = compare([v["sample"] for v in past]+[sample], rules)
        except Decline as e:
            if e.status != "insufficient_evidence":
                raise
            missing.add(e.reason)
    else:
        missing.add("insufficient_history")
    # Geometry indicates proximity, not force. The contact group is selected by the host
    # from the approved candidate, never inferred from the name of the object.
    contacts = {k for k in digits if digits[k] == "contact_likely"}
    obstructed = {k for k in digits if digits[k] == "obstructed"}
    opposed = None
    mode = w["contact_mode"]
    if mode == "opposition":
        opposed = (("thumb" in contacts and bool(contacts-{"thumb"})) if
                   contacts and w.get("opposing_geometry") is True else None)
        group = opposed is True
    elif mode == "hook":
        group = bool(contacts) and w.get("bar_captured") is True
    elif mode == "palm":
        group = sample is not None and w.get("palm_in_region") is True and w.get("palm_contact_observed") is True
    else:
        raise Decline("unsupported_contact_mode", "unsupported_capability")
    expected = set(w["expected_digits"])
    check(expected and expected <= set(DIGITS) | {"palm"}, "expected_digits")
    if mode != "palm":
        group = group and expected <= contacts
    missing.update(motion.get("unobservable", []))
    established_before = bool(past and past[-1]["grip"] in HOLD and not past[-1]["conflict"])
    if past and any(g["conflict"] or g["grip"] == "contact_lost" or g["submission"] is None for g in past):
        raise Decline("evidence_conflict", "insufficient_evidence", missing=["new_grasp_epoch"])
    grip = "unknown"
    following = motion["object_following"]
    conflict = False
    duration = last["paired_ns"]-rows[0]["paired_ns"]
    if w.get("separation_measured") is True and sample and seq is not None:
        if group or contacts or (measured_force is not None and measured_force > 0):
            conflict = True
        elif established_before and w["phase"] == "holding" and following is False:
            grip = "contact_lost"
        else:
            grip = "no_contact"
    elif (group and following is True and w["phase"] == "holding" and seq is not None
          and past and past[0]["contact_group_satisfied"] is True):
        grip = "grasp_established"
    elif (group and established_before and motion["stability"] == "stable_hold"
          and following is None and w["phase"] == "holding" and seq is not None):
        # Static hold may continue a verified relation, never establish a fresh lift.
        grip = "grasp_established"
    elif contacts or group:
        grip = "contact_likely"
    elif (digits and all(x == "no_residual" for x in digits.values())
          and w["phase"] in ("closing", "holding") and duration >= rules["min_contact_ns"]
          and w.get("empty_closure_observed") is True and sample):
        grip = "no_contact"
    if following is False and group and motion["stability"] not in ("slipping", "slip_suspected"):
        conflict = True
    if w["phase"] in ("released", "open") and (group or contacts):
        conflict = True
    if w.get("empty_closure_observed") and (group or contacts):
        conflict = True
    if "uncertainty_overlaps_tolerance" in motion.get("unobservable", []):
        missing.add("pose_uncertainty")
    if seq is None or duration < rules["min_contact_ns"]:
        grip = "unknown"
        missing.add("confirmed_contact_window")
    if conflict:
        grip = "unknown"
        missing.add("evidence_conflict")
    load = None
    if grip == "grasp_established" and following is True and w.get("load_test") and mode != "palm":
        test = w["load_test"]
        bound(test["epoch"] == w["grasp_epoch"] and test["instance_id"] == w["instance_id"])
        if (test.get("criterion_ref") and test.get("unassisted") is True and
                test.get("clear_of_support") is True and motion.get("measured_lift_m") is not None):
            load = (motion["measured_lift_m"] > number(test["minimum_lift_m"], 0) +
                    sample["position_error_m"] + past[0]["sample"]["position_error_m"])
            if load:
                grip = "load_verified"
    stability = motion["stability"]
    if (stability == "stable_hold" and (grip not in HOLD or not group)) or conflict or grip == "contact_lost":
        stability = "unknown"
    if grip == "unknown":
        missing.add("contact_not_verified")
    result = dict(side=side, object_id=objref["object_id"], grasp_epoch=w["grasp_epoch"],
                  phase=w["phase"] if seq is not None else "unknown", grip=grip, stability=stability,
                  digits=digits or dict.fromkeys(DIGITS, "unknown"), digit_evidence=links, drives=axes,
                  opposition=opposed, contact_group_satisfied=group if seq is not None else None,
                  object_following=following, load_verified=load, measured_force_N=measured_force,
                  measured_lift_m=motion.get("measured_lift_m"), obstructed=sorted(obstructed),
                  evidence_refs=[req["feedback_ref"], req["baseline_ref"], *w.get("history", [])],
                  missing=sorted(missing), submission=seq, command_refs=refs,
                  duration_ns=duration, last_paired_ns=last["paired_ns"],
                  valid_until_ns=min(profile["valid_until_ns"]-1, last["paired_ns"]+w["sync"]["max_age_ns"]),
                  recommended_action=("reconcile_evidence" if conflict or seq is None else
                                      "review_slip" if stability.startswith("slip") else
                                      "review_next_stage" if grip in HOLD else "verify_object_following"))
    record = dict(result, sample=sample, object_ref=objref, instance_id=w["instance_id"],
                  candidate_id=w["candidate_id"], baseline_ref=req["baseline_ref"],
                  profile_ref=w["hand_profile_ref"], mode=mode, contacts=sorted(contacts),
                  expected_digits=sorted(expected), terminal_known=w["terminal_known"],
                  measured_rad=last.get("measured_rad"), clock=w["sync"]["paired_clock"],
                  feedback_ref=req["feedback_ref"], other_hand=w.get("other_hand"),
                  conflict=conflict, rules_sha256=digest(rules), registration=w["frame_id"],
                  established_before=established_before)
    result["evidence_ref"] = view.put("grip", record)
    return result


def inspect_slip(view, req, budget):
    records = [view.get("grip", ref, history=True) for ref in req["evidence_refs"]]
    end = view.get("grip", req["evidence_refs"][-1])
    bound(end["object_ref"] == req["object_ref"])
    for rec in records:
        bound(rec["side"] == req["side"] and rec["grasp_epoch"] == req["grasp_epoch"]
              and rec["rules_sha256"] == end["rules_sha256"] and rec["candidate_id"] == end["candidate_id"]
              and rec["object_id"] == end["object_id"], "grasp_epoch_or_instance")
        evidence(not rec["conflict"] and rec["submission"] is not None, "evidence_conflict")
    rules = view.get("rules", end["baseline_ref"])
    bound(digest(rules) == end["rules_sha256"])
    result = compare([r["sample"] for r in records], rules)
    if end["grip"] == "contact_lost":
        result["stability"] = "unknown"
        result["unobservable"].append("contact_lost")
    if result["stability"] == "stable_hold" and end["grip"] not in HOLD:
        result["stability"] = "unknown"
        result["unobservable"].append("established_grip")
    result.update(side=req["side"], grasp_epoch=req["grasp_epoch"], evidence_refs=req["evidence_refs"],
                  contact_lost=end["grip"] == "contact_lost", missing=result["unobservable"])
    return result
