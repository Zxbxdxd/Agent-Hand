"""B74 comparison on recorded, explicitly registered public inputs. No scene stepping."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from .. import SIDES
from ..calibration import geometry_profile
from ..candidates import b74_id, ingest_b74, inspect_points
from ..common import check, digest, fingerprint, pose, rigid, twist
from ..registry import Binding, Registry
from ..service import Service
from .baseline import INVENTORY, SOLVER, read


def install_paths(allow, oven):
    """Import only independently pinned solver/geometry libraries, never a program ZIP."""
    source = oven/"sources/sim25w"
    runtime = allow/"runtime"
    check(fingerprint(allow/"inventory.json") == INVENTORY, "runtime_changed")
    check(fingerprint(source/"release.json") ==
          "b1cd7da1115f6f658e7655025de654e6a4aca83858437ecfbdff5f1ffaecd61f", "oven_changed")
    assets = read(allow/"inventory.json")
    release = read(source/"release.json")
    check(fingerprint(oven/"inventory.json") == release["inventory"], "oven_inventory")
    for folder, files, prefixes in (
            (allow, assets, ("runtime/", "hands/", "vision/chair.obj", "config/geometry.json")),
            (oven, read(oven/"inventory.json"), ("vision/cup.obj", "vision/handle.obj", "vision/door.obj")),
            (source, release["files"], ("rsi_oven2/", "rsi_cola/", "rsi_sim2real/"))):
        for name, sha in files.items():
            if name.startswith(prefixes) and (not name.startswith("runtime/") or name.endswith(".py")):
                p = folder/name
                check(p.resolve() == p and fingerprint(p) == sha, "binding_drift", path=name)
    sys.path[:0] = [str(source), str(runtime)]
    import rsi_sim2real
    rsi_sim2real.__path__.insert(0, str(source/"rsi_sim2real"))
    from rsi_agent_hand import provider
    check(Path(provider.__file__) == runtime/"rsi_agent_hand/provider.py"
          and fingerprint(Path(provider.__file__)) == SOLVER, "solver_import")
    return provider.AgentHand


def arms(observation, declarations, axes):
    """Forward kinematics from 29 measured angles. All other poses come from the public receipt."""
    robot = observation["robot"]
    check(len(robot["q_rad"]) == 29 and declarations["robot_only"], "public_state")
    joints = {j["joint_name"]: x for j, x in zip(axes["axes"][:29], robot["q_rad"])}
    world = {}
    for b in declarations["bodies"]:
        if not b.get("parent"):
            frame = pose(robot["base_T"])
        else:
            if b["parent"] not in world or any(j["name"] not in joints for j in b["joints"]):
                continue
            q = b["quat"]
            frame = world[b["parent"]] @ rigid(b["pos"], [*q[1:], q[0]])
            for j in b["joints"]:
                frame = frame @ twist(j["axis"], j["pos"], joints[j["name"]])
        world[b["name"]] = frame
    result = {}
    for side in SIDES:
        wrist = world["robot_1/"+side+"_wrist_yaw_link"]
        err = np.max(np.abs(wrist-pose(robot["hands"][side]["wrist_fk"])))
        check(err < 1e-5, "fk_mismatch", side=side, error=float(err))
        result[side] = world["robot_1/"+side+"_shoulder_pitch_link"][:3, 3].tolist()
    return result


def scene_for(provider, observation, options, shoulders, allow, oven, *, patch=None):
    from rsi_agent_hand.geometry import Surface, Scene
    from rsi_agent_hand.intent import normalized
    from rsi_vision.grasp_regions import resolve_region
    from rsi_oven2.manipulation import profile_regions
    from rsi_oven2.registrations import provenance
    robot, v = observation["robot"], observation["vision"]
    name, side = options["object_id"], options["side"]
    check(v["stale"] is False and v["source"] == "sam3_wapr_rgbd" and
          v["calibration"] == "current" and options["observation_id"] == v["frame_id"],
          "stale_recording")
    planes = []
    if name == "chair_upper":
        check(v["registered"] is True and all(v["registration_frames"][k] == v["frame_id"]
              for k in ("chair", "left", "right")), "missing_hand_frame")
        region = resolve_region(read(allow/"config/geometry.json")["grasp_registry"][name])
        mesh = allow/"vision/chair.obj"
        surface = Surface.read(mesh, region["mesh_sha256"], regions={region["name"]: region})
        reg = dict(observation_id=v["frame_id"], frame_id=v["frame_id"], object_id=name,
                   instance_id="seat", source=v["source"], calibration=v["calibration"],
                   frame_time_s=v["frame_time_s"], depth_time_s=v["frame_time_s"],
                   pose_source="current", world_T_object=v["registered_pose"])
    else:
        reg = v["registered"][name]
        check(reg["frame_id"] == reg["observation_id"] == v["frame_id"] and reg["pose_source"] == "current"
              and reg["frame_time_s"] == reg["depth_time_s"] and reg["source"] == v["source"]
              and name not in v.get("invalidated", []), "stale_registration")
        mesh = oven/"vision"/("cup.obj" if name == "cup" else "handle.obj")
        regions = profile_regions(reg["profile"])
        if name == "door":
            planes = [dict(id="panel", normal_object=[-1., 0., 0.], offset_m=-.0165)]
            if "pull_direction_object" in options:
                u = np.asarray(options["pull_direction_object"])
                n = np.asarray(regions["vertical_handle"]["axis_object"])
                v0 = u - n*(u@n)
                regions["vertical_handle"]["approach_object"] = (-v0/np.linalg.norm(v0)).tolist()
        surface = Surface.read(mesh, fingerprint(mesh), regions=regions)
    key = dict(frame_id=reg["frame_id"], instance_id=reg["instance_id"], object_id=name, mesh_sha256=surface.sha)
    binding = dict(provenance(reg), identity=key, side=side, world_T_object=reg["world_T_object"],
                   supports={}, support_observations={})
    if patch is not None:
        check(name == "cup" and patch["id"] == "visible_surface_"+reg["frame_id"], "unbound_support")
        planes.append(patch)
        support = np.eye(4)
        support[:3,3] = patch["root_world_m"]
        binding["support_observations"][patch["id"]] = reg["observation_id"]
        binding["supports"][patch["id"]] = dict(observation_id=reg["observation_id"],
                 world_T_object=support.tolist(), source=reg["source"], surface=patch, pose_source="current",
                 frame_id=reg["frame_id"],frame_time_s=reg["frame_time_s"], depth_time_s=reg["depth_time_s"])
    base = np.asarray(robot["base_T"])
    h = robot["hands"][side]
    scene = Scene(surface, binding, shoulders[side], h["fk"], provider.hands[side].named(np.array(h["command_rad"])),
                  support_planes=planes, pelvis_yaw=math.atan2(base[1, 0], base[0, 0]) if name!="chair_upper" else 0.,
                  frame_time_s=reg["frame_time_s"])
    params = {k: val for k, val in options.items() if k != "pull_direction_object"}
    return scene, normalized(params, binding, surface.regions)


def cases(captures):
    for row in captures:
        v = row["observation"]["vision"]
        opts = row["options"]
        for entry in opts:
            yield row, dict(entry, observation_id=v["frame_id"])


def compare_inputs(root, allow, oven):
    """Physical command, exposure and scene step counts are structurally zero."""
    from .history import percentile
    first = perf_counter_ns()
    factory = install_paths(allow, oven)
    provider = factory(allow/"hands", root/"geometry")
    profiles = [geometry_profile(read(allow/"hands"/s/"profile.json")) for s in SIDES]
    setup_ms = (perf_counter_ns()-first)/1e6
    data = read(root/"public-inputs.json")
    decl = read(root/"robot-only.json")
    check(fingerprint(root/"robot-only.json") == "2246df5885a702c12a62217e59af58a2f43f7a67f2bb0cdcc0ed0f2fc3981616",
          "robot_declarations")
    axes = read(root/"oven-static-axes.json")
    rows, chair, ids = [], None, {}
    for row, req in cases(data):
        obs = row["observation"]
        before = perf_counter_ns()
        shoulders = arms(obs, decl, axes)
        scene, normalized = scene_for(provider, obs, req, shoulders, allow, oven)
        t = perf_counter_ns()
        response = provider.generate(normalized, scene)
        after = perf_counter_ns()
        candidates = response.get("candidates", [])
        profile = profiles[SIDES.index(req["side"])]
        checks = []
        for c in candidates:
            candidate = provider.verify(c, scene.binding, request=normalized)
            check(candidate["status"] == "verified" and c["id"] == b74_id(c), "b74_verify")
            points, margin = inspect_points(c, profile)
            checks.append(dict(id=c["id"], knots=len(points), min_margin_rad=margin,
                               rank=c["preview"]["rank_score"], contacts=[x["digit"] for x in c["contacts"]],
                               body_checked=c["preview"]["body_checked"], load_verified=c["evidence"]["load_verified"]))
        identity = scene.binding["identity"]
        frame = identity["frame_id"]
        if req["object_id"] == "chair_upper":
            if not chair:
                binding = Binding("offline-g0001", row["program"], row["tools"], SOLVER,
                                  row["scene"], *(p["model_sha256"] for p in profiles), *(digest(p) for p in profiles),
                                  digest("kinematic-feedback/1"), frame, frame, 0, "recorded")
                chair = Registry(binding)
                for p in profiles:
                    chair.publish("profile", p["side"], p)
                tm = round(scene.binding["frame_time_s"]*1e9)
                chair.publish("object", "chair_upper", dict(identity, observation_id=frame,
                              cad_sha256=identity["mesh_sha256"], source=scene.binding["source"],
                              world_T_object=scene.binding["world_T_object"], calibration="current",
                              pose_source="current", depth_ns=tm, frame_ns=tm, hand_frames=obs["vision"]["registration_frames"],
                              regions={req["object_region"]: identity["mesh_sha256"]}))
            obj = dict(object_id="chair_upper", observation_id=frame, region=req["object_region"])
            ids[req["side"]] = [ingest_b74(chair, provider, c, scene.binding, normalized, req["side"], obj, SOLVER)
                                 for c in candidates]
        rows.append(dict(input=row["name"], frame_id=frame, side=req["side"], object_id=req["object_id"],
                         grasp_type=req["grasp_type"], request_sha256=digest(normalized), scene_sha256=digest(scene.evidence()),
                         prepare_ms=(t-before)/1e6, b74_wall_ms=(after-t)/1e6, solver_ms=response.get("solve_ms"),
                         v2_checks_ms=(perf_counter_ns()-after)/1e6, status=response["status"], reason=response.get("reason"),
                         starts=response.get("starts"), timeout=response.get("timeout"), count=len(checks),
                         search_complete=response.get("search_complete"), rejection_count=len(response.get("failures", [])),
                         candidates=checks, missing=[] if req["object_id"] == "chair_upper" else
                         ["same_frame_optical_hand_registration", "full_body_preview"], motion_authorized=False))
    pair = None
    if all(ids.get(s) for s in SIDES):
        chair.publish("pair_policy", "symmetric", dict(minimum_separation_m=.09, maximum_separation_m=.65,
                      minimum_overlap_ns=1, max_pairs=36))
        args = dict(relation="symmetric", continuation=[dict(phase=k) for k in (
            "approach", "pregrasp", "grasp", "squeeze", "hold")], **{
            s+"_request": dict(side=s, object_ref=obj, role="hold", candidate_ids=ids[s]) for s in SIDES})
        result = Service(chair).call("generate_bimanual_grasps", args, request_id="offline-pair", remaining_ms=1000)
        check(result["status"] == "completed", "joint_screen", reply=result)
        pair = dict(searched=result["searched"], screened=len(result["pairs"]), rejected=len(result["failures"]),
                    joint_preview_required=result["preview_required"], joint_verified=len(result["rank"]),
                    elapsed_ms=result["elapsed_ms"], source_release_allowed=result["source_release_allowed"],
                    thresholds="review_only_0.09_to_0.65_m")
    return dict(scope="public_recording_b74_geometry_and_v2_readback", physics_steps=0, model_called=False,
                robot_output=False, solver=str(sys.modules["rsi_agent_hand.provider"].__file__), solver_sha256=SOLVER,
                setup_ms=setup_ms, comparisons=rows, calls=len(rows), total_candidates=sum(r["count"] for r in rows),
                b74_ms=percentile(r["b74_wall_ms"] for r in rows), v2_ms=percentile(r["v2_checks_ms"] for r in rows),
                pair=pair, physical_acceptance=None)
