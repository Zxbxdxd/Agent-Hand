"""Exact candidate equivalence on one immutable public frame. Never imports an action program."""
from time import perf_counter_ns

from .. import SIDES
from ..calibration import geometry_profile
from ..common import Budget, check, digest, inv, pose
from ..registry import Binding, Registry
from ..routes import local_path_key
from ..synthesis import ReachProvider
from .baseline import SOLVER, read
from .history import percentile
from .solver import install_paths, scene_for, arms


def run(root, allow, oven):
    factory = install_paths(allow, oven)
    data = read(root/"batch.json")
    info = read(root/"fresh.json")
    obs = info["observation"]
    setup = perf_counter_ns()
    kernel = factory(allow/"hands", root/"kernel")
    body = read(root/"robot-only.json")
    shoulders = arms(obs, body, read(root/"oven-static-axes.json"))
    raw = data["requests"]
    check(len(raw) == 9, "changed_batch")
    scene, _ = scene_for(kernel, obs, raw[0], shoulders, allow, oven, patch=info["patch"])
    profile = [geometry_profile(kernel.hands[s].spec) for s in SIDES]
    robot = obs["robot"]["hands"]["right"]
    mount = inv(pose(robot["wrist_fk"]))@pose(robot["fk"])
    forecast = pose(scene.binding["world_T_object"])
    forecast[2,3] += .07
    length = {b["name"].split("/")[-1]:float(sum(v*v for v in b["pos"])**.5)
              for b in body["bodies"] if "parent" in b}
    upper = sum(length["right_"+k+"_link"] for k in ("shoulder_roll","shoulder_yaw","elbow"))
    fore = sum(length["right_"+k+"_link"] for k in ("wrist_roll","wrist_pitch","wrist_yaw"))
    setup_ms = (perf_counter_ns()-setup)/1e6
    reports = {}
    for name, reuse in (("separate",False),("batch",True)):
        gen = ReachProvider(kernel, root/name, solver_sha256=SOLVER)
        frame = obs["vision"]["frame_id"]
        b = Binding("recorded-compute",data["program"],data["tools"],gen.identity,
                    data["scene"],*(p["model_sha256"] for p in profile),*(digest(p) for p in profile),
                    data["feedback"],frame,frame,data["state"],"recorded")
        s = Registry(b)
        result = gen.generate_batch(raw, scene, Budget(90_000), view=s.view(), reuse=reuse,
                    wrist_T_palm=mount.tolist(), upper_m=upper, fore_m=fore, world_object_path=[forecast.tolist()])
        ids, keys, rejected = [], [], []
        for row in result["results"]:
            ids.append([v["id"] for v in row["candidates"]])
            keys.extend(local_path_key(v) for v in row["candidates"])
            rejected.append(row.get("failures"))
            for v in row["candidates"]:
                check(gen.verify(v, scene.binding)["status"] == "verified","verification_failure")
        reports[name]=dict(attempted=result["attempted"],elapsed_ms=result["elapsed_ms"],
            starts=sum(row["starts"] for row in result["results"]),reused=result["reused"],
            wall_ms=percentile(row["call_wall_ms"] for row in result["results"]),
            search_complete=result["search_complete"], candidates=ids, path_digest=digest(keys),
            distinct_paths=len(set(keys)), rejection_digest=digest(rejected))
    a,b=reports.values()
    parity=all(a[key]==b[key] for key in ("attempted","starts","candidates","path_digest",
                                          "distinct_paths","rejection_digest","search_complete"))
    return dict(scope="numerical_solve_only_same_single_observation", evidence=info["source"], setup_ms=setup_ms,
                reports=reports, same_ids_paths_rejections=parity,
                wall_ratio=a["elapsed_ms"]/b["elapsed_ms"], physics_steps=0,
                motion_authorized=False, robot_output=False, inputs_sha256=digest(raw))
