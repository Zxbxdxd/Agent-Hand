"""Local and continuous reach comparison at two separate historical camera states."""
from time import perf_counter_ns

import numpy as np

from ..common import Budget, check, inv, pose, rigid
from ..reach import RevoluteReach, horizontal_bound
from .baseline import read
from .solver import arms, install_paths, scene_for


def run(root, allow, oven):
    provider = install_paths(allow, oven)(allow/"hands", root/"door")
    from rsi_oven2.palm_geometry import arm_geometry, pose_advice
    from scipy.spatial.transform import Rotation
    decl, axes = read(root/"robot-only.json"), read(root/"oven-static-axes.json")
    lengths = {b["name"].split("/")[-1]: float(np.linalg.norm(b["pos"]))
               for b in decl["bodies"] if "parent" in b}
    # Same upper_from_pitch and fore definitions as the released ArmSpan.
    def span(names):
        return sum(lengths["left_"+k+"_link"] for k in names)
    upper = span(("shoulder_roll","shoulder_yaw","elbow"))
    fore = span(("wrist_roll","wrist_pitch","wrist_yaw"))
    cases = []
    for entry in read(root/"public-inputs.json"):
        if entry["name"] not in ("paired_view","second_door_view"):
            continue
        obs = entry["observation"]
        shoulder = arms(obs, decl, axes)["left"]
        h = obs["robot"]["hands"]["left"]
        mount = inv(pose(h["wrist_fk"])) @ pose(h["fk"])
        door = pose(obs["vision"]["registered"]["door"]["world_T_object"])
        pivot = door[:3, 3] + door[:3, :3] @ [.0235, .3825, 0.]
        record = dict(frame=obs["vision"]["frame_id"], sequence=entry["sequence"],
                      source=entry["source"], shoulder_to_handle_m=float(np.linalg.norm(door[:3, 3]-shoulder)),
                      wrist_reach_m=upper+fore, candidates=[], unsolved=[])
        for q in entry["options"]:
            if q["object_id"] != "door":
                continue
            scene, norm = scene_for(provider, obs, dict(q, observation_id=obs["vision"]["frame_id"]),
                                    {"left": shoulder}, allow, oven)
            batch = provider.generate(norm, scene)
            if not batch["candidates"]:
                record["unsolved"].append(dict(family=q["grasp_type"], reason=batch.get("reason")))
            for candidate in batch["candidates"]:
                check(provider.verify(candidate, scene.binding, request=norm)["status"] == "verified", "archive")
                start = perf_counter_ns()
                grip = candidate["grasp"][-1]
                palm = door @ rigid(grip["position_in_object_m"], grip["orientation_in_object_xyzw"])
                wrist = palm @ inv(mount)
                payload = dict(xyz=palm[:3, 3].tolist(), xyzw=Rotation.from_matrix(palm[:3,:3]).as_quat().tolist())
                first = pose_advice(arm_geometry(payload, shoulder, mount, upper, fore, obs["robot"]["base_T"]))
                arc = RevoluteReach(shoulder_m=shoulder, wrist_m=wrist[:3, 3].tolist(),
                        axis=door[:3, 2].tolist(), pivot_m=pivot.tolist(), signed_rad=-1.46, reach_m=upper+fore)
                summary = arc.current()
                bound = horizontal_bound([arc], Budget(100))
                record["candidates"].append(dict(id=candidate["id"], family=q["grasp_type"],
                        first_pose=first, continuous=summary, horizontal=bound,
                        elapsed_ms=(perf_counter_ns()-start)/1e6))
        cases.append(record)
    return dict(scope="recorded_registered_poses_fixed_shoulder_no_new_capture", cases=cases,
                source="CAM4 published door hinge and six requested turns up to -1.46 rad",
                no_multiframe_fusion=True, body_ik=False, right_hand_hold_evaluated=False,
                measured_field_clearance=None, robot_output=False, motion_authorized=False, physics_steps=0)
