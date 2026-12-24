"""Read-only start-state gate for the registered camera grasp path.

A pass only permits planning. The swept path, whole-body preview and final
physical authorization remain with the original worker.
"""
from time import perf_counter
import math

import numpy as np

from .common import require
from .intent import normalized


def extend(api):
    prepare = api["prepare_grasp"]
    prepare["parameters"]["properties"]["precheck_start"] = {
        "type": "boolean", "default": False,
        "description": (
            "Explicit side, single visual grasp only. Check measured two-foot "
            "support and the current palm/fingers against the observed tabletop "
            "before solving. Does not raise or move a hand. A blocked result "
            "has no candidate IDs. Re-plan after any action."
        ),
    }
    api["preview_held_placement"]["parameters"]["properties"]["placement_scope"] = {
        "type": "string", "enum": ["all", "first_ready"], "default": "all",
        "description": (
            "Provide poses in your own preference order. first_ready checks "
            "the prefix through the first offered place_arguments including "
            "all requested checks. Remaining poses are unassessed. No motion."
        ),
    }


def validate_request(name, args, runtime):
    if "precheck_start" in args:
        require(name == "prepare_grasp" and type(args["precheck_start"]) is bool,
                "invalid_precheck_start")
        if args["precheck_start"]:
            from rsi_vision.identity import truth_enabled
            require(runtime.get("simulation_space") == "vision" and not truth_enabled(),
                    "precheck_requires_registered_rgbd")
            require(args.get("side") in ("left", "right")
                    and args.get("intent", "grasp") == "grasp"
                    and not args.get("preserve_existing_grasp")
                    and not args.get("auto_raise"), "precheck_requires_explicit_single_hand")
    if "placement_scope" in args:
        require(name == "preview_held_placement"
                and args["placement_scope"] in ("all", "first_ready"),
                "invalid_placement_scope")


def measured_entry(session, side, table):
    from rsi_metatron.approach import assess_entry
    from rsi_metatron.depth_clearance import DepthClearance

    view = session.visual_objects[session.manipulation_id]
    patch = DepthClearance(view, session.model, session.runtime, side, table=table)
    fingers = session.data.qpos[patch.joints].copy()
    palm = session.hand_tf(side)
    require(np.isfinite(fingers).all() and np.isfinite(palm).all(), "nonfinite_hand")
    patch.measured_hand = {}
    gap, geom = patch._minimum([(palm, fingers)], measured=patch.measured_hand)
    require(all(math.isfinite(patch.measured_hand.get(part + "_minimum_m", math.nan))
                for part in ("palm", "fingers")), "missing_measured_geometry")
    return assess_entry(patch, session, {"side": side}, gap, geom, 1)


def reach_advice(session, side, scene):
    """Conservative fixed-shoulder bound, never a whole-body feasibility test."""
    import mujoco

    # A moving waist can change the origin, so this never rejects an approach.
    # Unknown is also the correct answer for a standalone hand fixture.
    unknown = {"scope": "current_shoulder", "reachable": None, "status": "unknown"}
    model = session.model
    prefix = "robot_1/" + session.runtime["mounts"][side]["hand_prefix"]
    try:
        shoulder = model.body("robot_1/" + side + "_shoulder_pitch_link").id
    except KeyError:
        return unknown
    points = []
    for g in range(model.ngeom):
        body = model.geom_bodyid[g]
        if (not model.body(body).name.startswith(prefix)
                or not (model.geom_contype[g] or model.geom_conaffinity[g])):
            continue
        length = float(np.linalg.norm(model.geom_pos[g]) + model.geom_rbound[g])
        while body != shoulder:
            if body == 0:
                return unknown
            length += float(np.linalg.norm(model.body_pos[body]))
            for j in range(model.body_jntadr[body], model.body_jntadr[body] + model.body_jntnum[body]):
                if model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_BALL):
                    return unknown
                length += 2 * float(np.linalg.norm(model.jnt_pos[j]))
            body = model.body_parentid[body]
        points.append(length)
    if not points or not np.isfinite(points).all():
        return unknown
    radius = max(points)
    local = scene.world[:3, :3].T @ (np.asarray(scene.shoulder_world_m) - scene.world[:3, 3])
    distance = float(np.linalg.norm(local - np.clip(local, *scene.surface.bounds)))
    return dict(unknown, status="body_motion_needed" if distance > radius else "not_excluded",
                target_distance_lower_m=distance, reach_upper_m=radius,
                shoulder_displacement_lower_m=max(0., distance - radius))


def check(session, query, scene, table):
    from rsi_metatron.agent_idle import balance_measurement
    from rsi_metatron.approach import ENTRY_MARGIN_M

    # Invalid contact, region and budget requests must not be disguised as
    # geometric failures, even if the hand starts below the table.
    normalized(query, scene.binding, scene.surface.regions)
    side = query["side"]
    feet = balance_measurement(session, {}, .02)
    state = dict(side=side, observation_id=query["observation_id"],
                 frame_id=scene.binding["identity"]["frame_id"],
                 foot_count=feet["loaded_foot_count"],
                 com_margin_m=feet.get("com_margin_m"),
                 margin_m=ENTRY_MARGIN_M, scope="measured_start_only",
                 swept_path_checked=False, motion_authorized=False,
                 reach=reach_advice(session, side, scene))
    if feet["loaded_foot_count"] != 2:
        return dict(state, status="two_feet_required", next_skill=None,
                    reason="both_feet_required")
    if table is None or table.source != "bound_rgbd" or not math.isfinite(table.height):
        return dict(state, status="entry_unknown", next_skill=None,
                    reason="observed_support_unavailable")
    entry = measured_entry(session, side, table)
    state["entry_clearance"] = entry
    if not entry["measured_hand"]["above_margin"]:
        correction = entry.get("hand_correction") or {}
        next_skill = correction.get("next_skill", "observe")
        return dict(state, status="raise_hand_required" if next_skill == "move_hand"
                    else "reposition_required", next_skill=next_skill,
                    reason="measured_hand_below_clearance")
    # A visible starting footprint is not required when the arm starts
    # outside the table. The full entry check is still mandatory.
    return dict(state, status="proceed_to_preview")


def prepare(session, args, query, scene_factory, generate):
    """Return a diagnostic instead of hand IDs for a blocked initial state."""
    start = perf_counter()
    observation = {}
    scene = scene_factory(session, query, observation)
    gate = check(session, query, scene, observation.get("table"))
    gate["elapsed_ms"] = round(1000 * (perf_counter() - start), 3)
    if gate["status"] == "proceed_to_preview":
        return generate(session, query, scene=scene), gate
    correction = (gate.get("entry_clearance") or {}).get("hand_correction")
    result = dict(completed=True, ready=False, physics_advanced=False,
                  status=gate["status"], reason=gate["reason"], next_skill=gate["next_skill"],
                  query=query, registration_confirmed=True, object_id=query["object_id"],
                  observation_id=query["observation_id"], start_check=gate,
                  assessments=[], grip_options=[], rank=[], hand_correction=correction,
                  approach_clearance_m=args.get("clearance_m", .12),
                  synthesis_timing_s={"agent_hand": 0.0},
                  preview_coverage=dict(mode=args.get("preview_scope", "all"),
                                        generated=0, assessed=0, complete_set=False,
                                        deferred_candidate_ids=[], solver_skipped=True))
    if correction and gate["next_skill"] == "move_hand":
        result.update(move_hand_arguments=correction["move_hand_arguments"],
                      retry_after="raise_hand_and_recheck")
    return result, gate

