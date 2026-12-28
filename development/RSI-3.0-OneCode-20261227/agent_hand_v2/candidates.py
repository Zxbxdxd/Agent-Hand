"""Versioned projection of verified B74 candidates, never a substitute for the host archive."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from time import perf_counter_ns

import numpy as np

from . import STAGES
from .calibration import limits
from .common import bound, check, clone, digest, evidence, number, rigid


def b74_id(c):
    # B74 uses ASCII-escaped canonical JSON, unlike the host's program JSON.
    raw = json.dumps({k: v for k, v in c.items() if k != "id"}, sort_keys=True, allow_nan=False,
                     separators=(",", ":")).encode()
    return "agent_hand-" + hashlib.sha256(raw).hexdigest()


def inspect_points(candidate, profile):
    names = profile["drive_names"]
    path = []
    prev = 0.
    last = None
    margin = float("inf")
    for stage in STAGES:
        check(1 <= len(candidate[stage]) <= 32, "phase_length")
        for row in candidate[stage]:
            t = number(row["time_s"], 0, 120)
            check(t - prev >= .02-1e-8, "non_monotonic_time")
            j = row["joints_rad"]
            _, room = limits(profile, j)
            q = np.array([j[k] for k in names])
            if last is not None:
                check(np.all(np.abs(q-last) <= (t-prev)*np.array(profile["max_speed_rad_s"])+1e-6),
                      "finger_speed")
            margin = min(margin, *room.values())
            xyz, quat = row["position_in_object_m"], row["orientation_in_object_xyzw"]
            rigid(xyz, quat)
            path.append(dict(stage=stage, time_s=t, xyz_m=xyz, orientation_xyzw=quat,
                             drive_names=names, joints_rad=q.tolist()))
            prev, last = t, q
    return path, float(margin)


def ingest_b74(store, provider, original, scene_binding, request, profile_ref, objref, solver_pin):
    """Called by a host that owns the active provider, current scene and source digest."""
    bound(original["version"] == "agent-hand/1.0", "expected_b74")
    return _ingest(store,provider,original,scene_binding,request,profile_ref,objref,solver_pin,"verified_b74")


def ingest_reach(store, provider, original, scene_binding, request, profile_ref, objref):
    from .synthesis import SYNTHESIS, ReachProvider
    bound(type(provider) is ReachProvider and original["version"] == SYNTHESIS, "expected_v2")
    return _ingest(store,provider,original,scene_binding,request,profile_ref,objref,
                   provider.identity,"verified_reach_v2")


def _ingest(store,provider,original,scene_binding,request,profile_ref,objref,solver_pin,source):
    view = store.view()
    bound(view.binding.solver == solver_pin, "solver_binding")
    verify = provider.verify(original, scene_binding, request=request)
    bound(verify["status"] == "verified" and verify["sha256"] == original["id"].split("-", 1)[1],
          "b74_archive")
    c = clone(original)
    side = c["side"]
    bound(b74_id(c) == c["id"] and c["binding"] == scene_binding and
          c["provider"] == "agent_hand" and c["schema"] == "GraspCandidateV1", "b74_identity")
    check(c["units"] == dict(length="m", angle="rad", orientation="xyzw", time="s",
                             position_frame="object", origin="hand_base"), "units")
    obj = view.object(objref, side=side)
    profile = view.get("profile", profile_ref)
    ident = scene_binding["identity"]
    bound(profile["model_sha256"] == c["model_sha256"] and profile["side"] == side and
          profile["profile_sha256"] == c["profile_sha256"], "hand_profile")
    bound(scene_binding["side"] == side and scene_binding["source"] == obj["source"] and
          scene_binding["observation_id"] == objref["observation_id"] and
          ident["object_id"] == objref["object_id"] and ident["frame_id"] == obj["frame_id"] and
          ident["instance_id"] == obj["instance_id"] and
          ident["mesh_sha256"] == obj["regions"][objref["region"]] and
          objref["region"] == c["object_region"] and
          digest(scene_binding["world_T_object"]) == digest(obj["world_T_object"]), "object_identity")
    waypoints, room = inspect_points(c, profile)
    evidence(c["contacts"] and c["constraints"]["required_contact_groups"], "missing_contact")
    check(c["preview"]["body_checked"] is False and c["evidence"]["load_verified"] is False,
          "unexpected_b74_evidence")
    record = dict(candidate_id=c["id"], parent_id=c.get("parent_id"), side=side,
                  object_ref=objref, instance_id=obj["instance_id"], source=source,
                  profile_ref=profile_ref, grasp_type=c["grasp_type"], path=waypoints,
                  margin_rad=room, contact_groups=c["constraints"]["required_contact_groups"],
                  contacts=[v["digit"] for v in c["contacts"]], score=c["preview"]["rank_score"],
                  score_parts=c["preview"]["components"], binding=view.binding.key(), v1=c,
                  preview_required=True, local_checked=True)
    store.publish("candidate", c["id"], record, expected=view.binding)
    return c["id"]


def generate(store, provider, scene, normalized, profile_ref, objref, solver_pin, budget):
    """One explicit local solve. The host still owns the original B74 request and budget."""
    budget.require()
    start = perf_counter_ns()
    view = store.view()
    view.object(objref, side=normalized["side"])
    bound(view.binding.solver == solver_pin and normalized["object_id"] == objref["object_id"]
          and normalized["observation_id"] == objref["observation_id"]
          and normalized.get("object_region") == objref["region"], "unbound_request")
    request = deepcopy(normalized)
    limit = min(request["budget"]["timeout_ms"], int(budget.remaining()))
    check(limit >= 1, "budget_exhausted", "budget_exhausted")
    request["budget"]["timeout_ms"] = limit
    result = provider.generate(request, scene)
    ids = []
    for item in result.get("candidates", []):
        if budget.remaining() <= 0:
            break
        bound(store.binding == view.binding)
        ids.append(ingest_b74(store, provider, item, scene.binding, request, profile_ref, objref, solver_pin))
    bound(store.binding == view.binding and store.disposition is None)
    return dict(candidate_ids=ids, solver_status=result.get("status"), reason=result.get("reason"),
                starts=result.get("starts"), solver_ms=result.get("solve_ms"),
                elapsed_ms=(perf_counter_ns()-start)/1e6, unprocessed=len(result.get("candidates", []))-len(ids),
                budget_remaining_ms=budget.remaining(), exhausted=not budget.remaining() or result.get("timeout", False),
                search_complete=result.get("search_complete"), failures=result.get("failures", []),
                physics_advanced=False, motion_authorized=False)


def current(view, cid):
    c = view.get("candidate", cid)
    bound(c["candidate_id"] == cid and c["binding"] == view.binding.key())
    obj = view.object(c["object_ref"], side=c["side"])
    bound(obj["instance_id"] == c["instance_id"], "instance_changed")
    return c


def preview_input(view, cid, *, forbidden_contacts, preserved_contacts):
    """No implicit open contact policy. Required and forbidden groups are always explicit."""
    c = current(view, cid)
    evidence(c["contact_groups"] and forbidden_contacts is not None and preserved_contacts is not None,
             "contact_policy_missing")
    check(isinstance(forbidden_contacts, list) and isinstance(preserved_contacts, list), "contact_schema")
    body = dict(candidate_id=cid, side=c["side"], effector_frame="hand_base", reference_frame="object",
                waypoints=c["path"], required_contacts=c["contact_groups"],
                forbidden_contacts=forbidden_contacts, preserved_contacts=preserved_contacts,
                object_ref=c["object_ref"], evaluated_state=view.binding.key())
    return dict(body, trajectory_digest=digest(body))

def revised_b74(view, provider, scene, proposal_id, budget):
    """Re-check a single proposal against the actual B74 archive. No pre-approval survives.

    The caller, never a measurement callback, explicitly requests this second check.
    This returns another *candidate*, not a controller reference or an executable path.
    """
    budget.require()
    proposal = current(view, proposal_id)
    bound(proposal["source"] == "bounded_drive_proposal" and proposal["local_checked"] is False)
    parent = current(view, proposal["parent_id"])
    grip = view.get("grip", proposal["grip_ref"])
    bound(grip["candidate_id"] == parent["candidate_id"] and not grip["conflict"]
          and grip["instance_id"] == parent["instance_id"] and grip["terminal_known"], "feedback_identity")
    original = parent["v1"]
    bound(original["binding"] == scene.binding and original["id"] == parent["candidate_id"])
    profile = view.get("profile", parent["profile_ref"])
    before = original["squeeze"][-1]
    last = proposal["path"][-1]
    bound(last["drive_names"] == profile["drive_names"] and last["stage"] == "squeeze")
    joints = dict(zip(last["drive_names"], last["joints_rad"]))
    changed = {k for k, value in joints.items() if value != before["joints_rad"][k]}
    name = proposal["changed_drive"]
    bound(changed == {name} and abs(joints[name]-before["joints_rad"][name]-proposal["correction_rad"]) < 1e-9,
          "modification_outside_proposal")
    receipt = provider.edit(original, scene, [dict(stage="squeeze", index=len(original["squeeze"])-1,
                                                   joints_rad=joints, time_s=last["time_s"])])
    budget.require()
    if receipt.get("status") != "completed":
        return dict(status=receipt.get("status", "no_solution"), reason=receipt.get("reason"),
                    original_retained=True, motion_authorized=False, **budget.receipt())
    child, = receipt["candidates"]
    bound(child["evidence"]["parent_id"] == original["id"] and child["id"] == b74_id(child)
          and provider.verify(child, scene.binding)["status"] == "verified", "revision_identity")
    path, room = inspect_points(child, profile)
    bound(path == proposal["path"] and child["constraints"]["required_contact_groups"] == parent["contact_groups"],
          "contact_group_lost")
    updated = dict(proposal, candidate_id=child["id"], local_checked=True, source=parent["source"]+"_edit",
                   v1=child, margin_rad=room, score=child["preview"]["rank_score"],
                   score_parts=child["preview"]["components"], proposal_id=proposal_id)
    view.pending["candidate", child["id"]] = updated
    budget.require()
    view.registry.commit(view)
    return dict(status="completed", candidate_id=child["id"], parent_id=original["id"],
                proposal_id=proposal_id, local_checked=True, preview_required=True,
                motion_authorized=False, physics_advanced=False, **budget.receipt())
