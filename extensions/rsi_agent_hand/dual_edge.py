"""An explicit second-hand wrap on the same registered long edge.

This adapter is intentionally limited to the original full-truth chair task.
The right-hand binding is retained. The second hand has its own solved
trajectory, digest, current observation and preview. No mirroring of a stored
candidate, inferred thumb assignment, or execution from a provisional ID.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np

from . import PHASES
from .bimanual import aabb, samples
from .catalog import binding_for, check_timing
from .common import Rejection, canonical, digest, frame, require, seal
from .geometry import Scene, Surface
from .top_edge import shifted_patch


def gap(left, candidate, bounds):
    """Conservative interval separation from a stationary right hand in object coordinates."""
    steps = samples(left, candidate)
    distance = float("inf")
    for t in np.linspace(steps[0][0], steps[-1][0], 25):
        lo, hi = aabb(left, steps, t)
        distance = min(
            distance,
            float(
                np.linalg.norm(
                    np.maximum.reduce([lo - bounds[1], bounds[0] - hi, np.zeros(3)])
                )
            ),
        )
    return distance


def targets(obj, candidate):
    require(
        candidate["side"] == "left" and candidate["provider"] == "agent_hand",
        "second_source",
        "source_mismatch",
    )
    high = obj @ frame(candidate["pregrasp"][0])
    end = obj @ frame(candidate["grasp"][-1])
    outside = high.copy()
    outside[:3, 3] -= 0.11 * obj[:3, 2]
    return [outside, high, end]


def evidence(session, binding):
    from rsi_vision.grasp_regions import resolve_region

    entry = session.runtime["grasp_registry"][session.manipulation_id]
    r = shifted_patch(resolve_region(entry, side="left"), "left")
    folder = Path(session.runtime_directory).resolve()
    mesh = (folder / entry["scene_directory"] / "shape.obj").resolve()
    require(mesh.is_relative_to(folder), "unregistered_mesh_path", "source_mismatch")
    surface = Surface.read(
        mesh, binding["identity"]["mesh_sha256"], regions={r["name"]: r}
    )
    robot = session.robot
    hand = session.hands["left"]
    view = Scene(
        surface,
        binding,
        robot.body_tf("left_shoulder_pitch_link")[:3, 3].tolist(),
        session.hand_tf("left").tolist(),
        dict(zip(hand.profile.active, hand.state["command"].tolist())),
        pelvis_yaw=float(robot.yaw),
        frame_time_s=float(session.data.time),
    )
    other = session.hands["right"]
    right = session._agent_hand.hands["right"]
    t = np.linalg.inv(view.world) @ session.hand_tf("right")
    measured = np.asarray(session.data.qpos[other.qadr])
    require(
        measured.shape == right.data.qpos.shape
        and np.isfinite(measured).all()
        and list(other.profile.names) == list(right.profile.names),
        "missing_right_encoders",
        "insufficient_observation",
    )
    # Forward kinematics in the planner's independent hand replica only.
    import mujoco as mj

    right.data.qpos[:] = measured
    mj.mj_kinematics(right.model, right.data)
    mj.mj_comPos(right.model, right.data)
    cloud = right.support(0) @ t[:3, :3].T + t[:3, 3]
    return view, r, (cloud.min(0), cloud.max(0))


def identity(session, name, arguments):
    # Keep all original same-chair checks, including real opposition on the right.
    from rsi_vision import truth_registration
    from rsi_vision.identity import truth_enabled
    from rsi_vision.registered_grasp import _paired_arguments

    obj = session.manipulation_id
    require(
        truth_enabled() and obj == "chair_upper", "paired_grasp_requires_truth_backrest"
    )
    allowed = {"side", "preserve_existing_grasp", "observation_id"}
    execute = name == "grasp_object"
    allowed.update(("action", "candidate_id") if execute else ("object_id",))
    require(
        name in ("prepare_grasp", "grasp_object")
        and set(arguments) <= allowed
        and arguments.get("side") == "left"
        and arguments.get("preserve_existing_grasp") is True
        and arguments.get("action", "grasp") == "grasp"
        and (execute or arguments.get("object_id") == obj),
        "invalid_paired_grasp_arguments",
    )
    probe = {"side": "left", "object_id": obj, "preserve_existing_grasp": True}
    if "observation_id" in arguments:
        probe["observation_id"] = arguments["observation_id"]
    if execute:
        require(
            arguments.get("candidate_id") and probe.get("observation_id"),
            "paired_id_required",
        )
    right = next(
        (
            v
            for v in session.catalog["candidates"]
            if v.get("id") == session.candidate_reference
        ),
        None,
    )
    require(
        right and right["side"] == "right", "paired_right_binding", "stale_observation"
    )
    session._agent_hand.verify(right, right["binding"])
    try:
        mark = _paired_arguments(session, probe, execute=False)
    except ValueError as exc:
        raise Rejection("stale_observation", str(exc)) from exc
    current = truth_registration.snapshot(session, obj)
    bound = binding_for(
        "left", {obj: current}, obj, mark["observation_id"], (), space="full_truth"
    )
    action = {
        "route": "second_wrap",
        "first_id": right["id"],
        "first_observation": session.registered_observation,
        "kinematics_pin": mark["candidate_id"],
        "second_observation": bound["observation_id"],
    }
    return bound, action


def contact_report(session, side, groups):
    """Instrumented simulator receipt. Never infer actual contact from a finger target."""
    import mujoco

    prefix = "robot_1/" + session.runtime["mounts"][side]["hand_prefix"]
    require(
        prefix.endswith("/") and prefix != "robot_1/", "hand_prefix", "source_mismatch"
    )
    matched = set()
    wrench = np.zeros(6)
    for i, c in enumerate(session.data.contact):
        if c.efc_address < 0:
            continue
        a, b = map(int, session.model.geom_bodyid[c.geom])
        if (a in session.object_bodies) == (b in session.object_bodies):
            continue
        name = session.model.body(b if a in session.object_bodies else a).name or ""
        if not name.startswith(prefix):
            continue
        mujoco.mj_contactForce(session.model, session.data, i, wrench)
        if wrench[0] > 0.03:
            matched.add(name)
    # Profile groups are local link names. Only strip the exact validated
    # mount prefix for this hand, never arbitrary parents or digit labels.
    local = {v.removeprefix(prefix) for v in matched}
    return {
        "measured_bodies": sorted(matched),
        "profile_bodies": sorted(local),
        "missing_groups": [g for g in groups if not local.intersection(g)],
        "required_groups": groups,
        "source": "simulation_contact",
        "time_s": float(session.data.time),
    }


def run(session, name, args):
    from rsi_metatron import paired_grasp
    from rsi_metatron.dual_carry import measured

    from .bridge import checkpoint, grip_snapshot, save_generation

    bound, action = identity(session, name, args)
    solver = session._agent_hand
    begin = float(session.data.time)
    report = {
        "grasp_provider": "agent_hand",
        "object_id": session.manipulation_id,
        "right_candidate_id": action["first_id"],
        "right_observation_id": action["first_observation"],
        "registration_preserved": True,
        "side": "left",
        "observation_id": bound["observation_id"],
    }
    if name == "prepare_grasp":
        scene, region, occupied = evidence(session, bound)
        query = {
            "side": "left",
            "object_id": session.manipulation_id,
            "observation_id": bound["observation_id"],
            "grasp_type": "power_wrap",
            "intent": "grasp_and_push",
            "object_region": region["name"],
            "budget": {
                "starts": 10,
                "iterations": 42,
                "max_candidates": 5,
                "timeout_ms": 8000,
            },
            "contact_intent": {"role": "push", "loads": ["push"]},
        }
        output = solver.generate(query, scene)
        save_generation(session, scene, query, output)
        if not output["completed"]:
            return {**report, **output, "observation": session.observe()}
        assessments = []
        for c in output["candidates"]:
            distance = gap(solver.hands["left"], c, occupied)
            diag = paired_grasp.preview(session, candidate=c)
            ready = bool(diag.get("reachable") and distance >= 0.006)
            row = {
                "candidate": c,
                "candidate_id": c["id"],
                "kinematics": diag,
                "executable": ready,
                "measured_right_hand_gap_m": distance,
                "clearance_scope": "hand samples during final approach and closure",
                "reason": "right_hand_clearance"
                if distance < 0.006
                else diag["status"],
            }
            if ready:
                solver.archive.permit(c, *grip_snapshot(session), action, row)
                row["grasp_arguments"] = {
                    "candidate_id": c["id"],
                    "side": "left",
                    "preserve_existing_grasp": True,
                    "observation_id": bound["observation_id"],
                }
            else:
                solver.archive.approvals.pop(c["id"], None)
            assessments.append(row)
        checkpoint(session)
        ready = next((r for r in assessments if r["executable"]), None)
        note = {
            "action": action,
            "rank": output["rank"],
            "assessments": assessments,
            "time_s": begin,
        }
        seal(
            session.output
            / "hand-audit"
            / ("paired-preview-" + digest(note) + ".json"),
            canonical(note),
        )
        return dict(
            report,
            completed=True,
            ready=bool(ready),
            assessments=assessments,
            status="paired_grasp_prepared" if ready else "paired_grasp_declined",
            physics_advanced=False,
            candidate_count=len(assessments),
            rank=output["rank"],
            grasp_arguments=ready and ready["grasp_arguments"],
            observation=session.observe(),
        )
    c = next(
        (x for x in session.catalog["candidates"] if x["id"] == args["candidate_id"]),
        None,
    )
    require(
        c and c.get("side") == "left", "wrong_second_candidate", "stale_observation"
    )
    solver.verify(c, bound)
    check_timing(c, session.hands["left"].profile)
    solver.archive.check_permit(c, *grip_snapshot(session), action)
    selection = {
        "candidate_id": c["id"],
        "submitted": deepcopy(args),
        "paired": action,
        "order": session.synthesis_status["rank"],
        "intent_sha256": c["request_sha256"],
        "compiled": {k: c[k] for k in PHASES},
        "time_s": begin,
    }
    seal(
        session.output / "hand-audit" / ("selected-" + digest(selection) + ".json"),
        canonical(selection),
    )
    session.commands.append(
        {
            "name": name,
            "time_s": begin,
            "object_id": session.manipulation_id,
            "arguments": dict(args),
        }
    )
    try:
        result = paired_grasp.run(session, candidate=c)
    except (
        RuntimeError,
        KeyError,
        ValueError,
        IndexError,
        np.linalg.LinAlgError,
    ) as exc:
        result = {
            "completed": False,
            "status": "paired_grasp_failed",
            "error": str(exc),
            "contact_established": False,
        }
    contacts = contact_report(
        session, "left", c["constraints"]["required_contact_groups"]
    )
    if result.get("completed"):
        if (
            measured(session)
            and result.get("contact_established")
            and not contacts["missing_groups"]
        ):
            session.pending_squeeze = None
            session._hand_targets["left"] = {
                "object_id": session.manipulation_id,
                "observation_id": session.registered_observation,
            }
        else:
            result.update(
                completed=False,
                contact_established=False,
                status="bilateral_contact_unconfirmed",
            )
    if not result.get("completed"):
        result.setdefault("error", result.get("status"))
    return {
        **report,
        **result,
        "selected_id": c["id"],
        "contact_observation": contacts,
        "observation": session.observe(),
        "physics_advanced": float(session.data.time) > begin,
    }
