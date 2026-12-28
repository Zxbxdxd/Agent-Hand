"""Pure geometric equivalence and optional free-arm clearance hypotheses."""
from __future__ import annotations

import numpy as np

from . import SIDES, STAGES
from .common import bound, check, clone, digest, evidence, number, pose, vec


def local_path_key(c):
    """A key for *geometric screening*, not for deduplicating identity or authorizations.

    Bind every local knot, time, stage, contact region and restriction. A changed
    observation or joint model can never reuse even a geometric hypothesis.
    """
    return digest(dict(side=c["side"], binding=c["binding"], profile=c["profile_sha256"],
                  model=c["model_sha256"], units=c["units"], family=c["grasp_type"],
                  region=c["object_region"], constraints=c["constraints"], contacts=c["contacts"],
                  knots=[c[k] for k in STAGES]))


def representatives(candidates):
    groups = {}
    for c in candidates:
        key = local_path_key(c)
        groups.setdefault(key, []).append(c)
    out = []
    for k, items in groups.items():
        sort = sorted(items, key=lambda r:(-r["preview"]["rank_score"],r["id"]))
        out.append(dict(key=k, representative=sort[0], equivalents=[r["id"] for r in sort[1:]]))
    return sorted(out,key=lambda e:(-e["representative"]["preview"]["rank_score"], e["key"]))


def free_arm_options(segments, *, measured, free_side, role, segment_index, offsets_m, max_displacement_m):
    """Offer alternate references only when explicitly asked. Does not dispatch or amend a plan."""
    check(free_side in SIDES and type(segment_index) is int and 0 <= segment_index < len(segments)
          and 0 < len(offsets_m) <= 12, "free_arm_request")
    evidence(role == "free" and all(free_side not in x for x in segments), "partner_not_free")
    h = measured["hands"][free_side]
    evidence(np.max(abs(vec(h["command_rad"], 6))) <= .15 and
             np.max(abs(vec(h["encoder_rad"], 6)-vec(h["command_rad"], 6))) <= .085, "not_open_hand_evidence")
    base = pose(measured["base_T"])
    side = np.cross([0.,0.,1.],base[:3,0])
    check(np.linalg.norm(side)>.01, "heading")
    side *= (1. if free_side=="left" else -1.)/np.linalg.norm(side)
    maximum = number(max_displacement_m, 0., .8)
    result = []
    for delta in offsets_m:
        d = number(delta, 0., maximum)
        request = clone(segments)
        request[segment_index][free_side] = dict(use_measured=True, express="world", delta_m=(side*d).tolist())
        result.append(dict(segments=request, offset_m=d, side=free_side, segment_index=segment_index,
                      reference_frame="horizontal_base", original_digest=digest(segments),
                      requires_new_full_preview=True, motion_authorized=False))
    return result

def bracket_empty(first, second, *, side, fractions, seconds, settle_s):
    """Interpolate an explicit pair of measured, empty *geometric requests*.

    Not a firmware correction. No finger, approval or contact binding can be carried over.
    The Toolkit must check both the hand state and the entire new path before consideration.
    """
    from scipy.spatial.transform import Rotation, Slerp
    check(side in SIDES and 0 < len(fractions) <= 8, "invalid_bracket")
    check(all(set(r) == {"use_measured","express","delta_m","rotvec"} and
              r["use_measured"] is True and r["express"] == "world" for r in (first,second)),
          "measured_free_reference_only")
    begin, end = vec(first["delta_m"]), vec(second["delta_m"])
    rotation = Slerp([0.,1.], Rotation.from_rotvec([vec(first["rotvec"]), vec(second["rotvec"])]))
    result = []
    for t in fractions:
        check(0 < number(t) < 1, "invalid_fraction")
        goal = dict(use_measured=True,express="world",delta_m=(begin+t*(end-begin)).tolist(),
                    rotvec=rotation(t).as_rotvec().tolist())
        result.append(dict(segments=[dict(seconds=number(seconds,.04,15.),settle_s=number(settle_s,0,.6),
                                         **{side:goal})], fraction=t, side=side,
                           requested_preview_only=True, motion_authorized=False))
    return result

def retract_options(measured, side, *, shoulder_m, role, travel_m, fractions, seconds, settle_s):
    """Non-contact retreat choices inside the measured shoulder arc, in the measured torso frame.

    Preserves finger targets and the other arm. Returns only relative references for a new preview.
    The caller controls the allowed travel, the forward/lateral/up direction weights and timing.
    """
    evidence(role == "free" and side in SIDES, "partner_not_free")
    h = measured["hands"][side]
    evidence(np.max(abs(vec(h["command_rad"], 6))) <= .15 and
             np.max(abs(vec(h["encoder_rad"], 6)-vec(h["command_rad"], 6))) <= .085, "not_open_hand_evidence")
    body = pose(measured["base_T"])
    hand = pose(h["fk"])
    shoulder = vec(shoulder_m)
    delta = hand[:3,3]-shoulder
    magnitude = number(travel_m,.01,.30)
    check(0 < len(fractions) <= 24, "retreat_options")
    result = []
    for v in fractions:
        rel = vec(v)
        check(rel[0] < 0 and rel[1] >= 0 and rel[2] > 0, "retreat_direction")
        if side == "left":
            rel[1] *= -1.
        move = body[:3,:3] @ (rel/np.linalg.norm(rel)*magnitude)
        # Straight-segment sufficient condition for monotonically decreasing radius.
        # The host still checks its actual time-parameterized result independently.
        if (delta+move) @ move >= 0.:
            continue
        hand_ref = dict(use_measured=True, express="world", delta_m=move.tolist(), rotvec=[0.,0.,0.])
        seg = dict(seconds=number(seconds,.04,15.),settle_s=number(settle_s,0.,.6),**{side:hand_ref})
        result.append(dict(segments=[seg], role=role, side=side, predicted_travel_m=magnitude,
                           intended_direction=v, measured_state=digest(measured), requires_new_full_preview=True,
                           contact_permitted=False, motion_authorized=False))
    return result

def wrist_variations(option, measured, axes_and_angles):
    """Explore explicitly bounded free-hand orientation alternatives while preserving translation."""
    check(option.get("role") == "free" and option["contact_permitted"] is False and
          option["motion_authorized"] is False and option["measured_state"] == digest(measured),
          "unbound_free_hand_option")
    side = option["side"]
    hand = pose(measured["hands"][side]["fk"])
    check(len(option["segments"]) == 1 and 0 < len(axes_and_angles) <= 12, "rotation_budget")
    results = []
    for axis, rad in axes_and_angles:
        check(axis in ("x","y","z"), "rotation_axis")
        row = clone(option)
        spec = row["segments"][0][side]
        check(spec.get("use_measured") is True and spec.get("express") == "world"
              and set(spec) == {"use_measured","express","rotvec","delta_m"}, "not_a_free_reference")
        spec["rotvec"] = (hand[:3,"xyz".index(axis)]*number(rad,-.5,.5)).tolist()
        row.update(axis_in_hand=axis, angle_rad=rad)
        results.append(row)
    return results
