"""Read-only B74 edit round-trip, with clearly synthetic missing-finger evidence."""
from time import perf_counter_ns

from .. import SIDES
from ..candidates import ingest_b74, revised_b74
from ..common import Budget, check, digest
from ..registry import Binding, Registry
from ..service import Service
from .baseline import SOLVER, read
from .solver import arms, install_paths, scene_for


def run(root, allow, oven, *, variant=False):
    from ..tests import fixtures
    fixtures.HANDS = allow/"hands"
    fixtures.profile.cache_clear()
    factory = install_paths(allow, oven)
    provider = factory(allow/"hands", root/"rev")
    profiles = [fixtures.profile(s) for s in SIDES]
    row = next(d for d in read(root/"public-inputs.json") if d["name"] == "grip_view")
    obs = row["observation"]
    shoulders = arms(obs, read(root/"robot-only.json"), read(root/"oven-static-axes.json"))
    frame = obs["vision"]["frame_id"]
    log = []
    if variant:
        from ..synthesis import ReachProvider
        from ..candidates import ingest_reach
        from ..common import inv, pose
        import numpy as np
        kernel = provider
        provider = ReachProvider(kernel, root/"rev2", solver_sha256=SOLVER)
        lengths = {v["name"].split("/")[-1]:float(np.linalg.norm(v["pos"]))
                   for v in read(root/"robot-only.json")["bodies"] if "parent" in v}
    for opt in row["options"]:
        side = opt["side"]
        scene, normalized = scene_for(provider, obs, dict(opt, observation_id=frame), shoulders, allow, oven)
        if variant:
            hand = obs["robot"]["hands"][side]
            mount = inv(pose(hand["wrist_fk"])) @ pose(hand["fk"])
            def length(keys):
                return sum(lengths[side+"_"+v+"_link"] for v in keys)
            result = provider.generate(normalized, scene, Budget(normalized["budget"]["timeout_ms"]),
                   upper_m=length(("shoulder_roll","shoulder_yaw","elbow")),
                   fore_m=length(("wrist_roll","wrist_pitch","wrist_yaw")),
                   wrist_T_palm=mount.tolist(),world_object_path=[])
        else:
            result = provider.generate(normalized, scene)
        for n, c in enumerate(result.get("candidates", [])):
            start = perf_counter_ns()
            binding = Binding("local-edit-"+side+str(n), row["program"], row["tools"], provider.identity if variant else SOLVER, row["scene"],
                              *(p["model_sha256"] for p in profiles), *(digest(p) for p in profiles),
                              digest("synthetic-encoders"), frame, frame, 0, "recorded")
            s = Registry(binding, domain="fixture")
            profile = fixtures.profile(side)
            s.publish("profile", side, profile)
            s.publish("rules", side+"-rules", fixtures.rules(profile, c["grasp_type"]))
            b = scene.binding
            region = c["object_region"]
            obj = dict(object_id="chair_upper", observation_id=frame, region=region)
            # This session is a fixture. No claim that this actual chair was grasped or moved.
            s.publish("object", "chair_upper", dict(b["identity"], observation_id=frame,
                      cad_sha256=b["identity"]["mesh_sha256"], source=b["source"],
                      world_T_object=b["world_T_object"], calibration="current", pose_source="current",
                      depth_ns=10**9, frame_ns=10**9, hand_frames=obs["vision"]["registration_frames"],
                      regions={region:b["identity"]["mesh_sha256"]}, clock="fixture_clock", rotation_observable=True,
                      position_error_m=.001, angle_error_rad=.001))
            cid = (ingest_reach(s, provider, c, b, normalized, side, obj) if variant else
                   ingest_b74(s, provider, c, b, normalized, side, obj, SOLVER))
            w = fixtures.feedback(s, obj, side=side, candidate=cid, digits=["thumb","index","ring","pinky"],
                                  palm=b["world_T_object"])
            w.update(grasp_type=c["grasp_type"], instance_id=b["identity"]["instance_id"],
                     expected_digits=["thumb","index","middle","ring","pinky"],
                     other_hand=dict(role="hold", verified=True))
            w.pop("load_test")
            target = c["squeeze"][-1]["joints_rad"]
            actual = [target[k] for k in profile["drive_names"]]
            for cmd in w["commands"].values():
                cmd["sent_rad"] = actual
            for sample in w["samples"]:
                sample["measured_rad"] = [max(0., v-(.002 if j == 3 else .047)) for j,v in enumerate(actual)]
            g = fixtures.read_grip(s, w)
            axis = profile["drive_names"][3]
            q = fixtures.request("refine_grasp", candidate_id=cid, grip_ref=g["evidence_ref"],
                  allowed_drives=[axis], adjustment_bounds=[dict(drive=axis, lower_rad=0., upper_rad=.01)])
            proposed = Service(s).compute(q, remaining_ms=250)
            edit = None
            if proposed["status"] == "completed":
                edit = revised_b74(s.view(), provider, scene, proposed["candidate_id"], Budget(2000))
                check(not edit["motion_authorized"], "unexpected_motion")
            check(provider.verify(c, b)["status"] == "verified", "lost_parent")
            log.append(dict(parent_id=cid, side=side, synthetic_contact=g["grip"], proposed=proposed["status"],
                            changed_drive=axis, reason=proposed.get("reason"), b74_recheck=edit,
                            original_verified=True, elapsed_ms=(perf_counter_ns()-start)/1e6))
    return dict(scope="V2_geometry_synthetic_feedback_only" if variant else "B74_geometry_synthetic_feedback_only", cases=log, evaluated=len(log),
                proposed=sum(x["proposed"] == "completed" for x in log),
                checked=sum((x["b74_recheck"] or {}).get("status") == "completed" for x in log),
                full_previews=0, execution=None, physical_acceptance=None, motion_authorized=False, robot_output=False)
