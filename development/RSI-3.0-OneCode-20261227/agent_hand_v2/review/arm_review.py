"""Robot CAD pre-screen of current B74 hypotheses, with no motor model and no environment."""
from __future__ import annotations

import hashlib
import io
from time import perf_counter_ns

import numpy as np

from ..common import check, digest, pose
from .baseline import T, V, read


def pack_assets(add, observed=None):
    """Serialize only immutable geometry. The full scene, textures and joints are not sent."""
    from lab.review_m49_sweep import xmlmodel
    from lab.static_g1 import FILES
    from .history import receipts, FILES as traces
    observed = observed or receipts(traces["lift-83"])[7]["output"]["observation"]["robot"]
    model = xmlmodel(observed, namespaced=True)
    declarations = read(T/"analysis/resumed-20261227/robot-only.json")
    required = {g["mesh"] for b in declarations["bodies"] for g in b["geoms"] if "mesh" in g}
    keep = {}
    for i in range(model.nmesh):
        v, f = model.mesh_vertadr[i], model.mesh_faceadr[i]
        points = model.mesh_vert[v:v+model.mesh_vertnum[i]]
        faces = model.mesh_face[f:f+model.mesh_facenum[i]]
        key = hashlib.sha256(points.tobytes()+faces.tobytes()).hexdigest()
        if key in required:
            keep[key] = (points, faces)
    arrays = {}
    for idx, kind in enumerate(("vert", "face")):
        groups = [v[idx] for v in keep.values()]
        counts = np.asarray([len(v) for v in groups])
        arrays.update({"mesh_"+kind: np.concatenate(groups), "mesh_"+kind+"adr": np.cumsum(counts)-counts,
                       "mesh_"+kind+"num": counts})
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    add("robot-mesh-subset.npz", buf.getvalue())
    add("lab/review_m49_sweep.py", (V/"review/mesh_input.py").read_bytes())
    for name in ("arm_screen", "static_g1", "tracking_history"):
        add("lab/"+name+".py", (T/"lab"/(name+".py")).read_bytes())
    for name, sha in FILES.items():
        path = T/"analysis/resumed-20261227"/name
        check(hashlib.sha256(path.read_bytes()).hexdigest() == sha, "asset_changed")
        add("analysis/resumed-20261227/"+name, path.read_bytes())
    add("examples/oven-static-axes.json", (T/"examples/oven-static-axes.json").read_bytes())


def _plan(screen, provider, candidates, segments):
    """Invoke the same preview-only dual planner. Do not enter Coordinator.apply."""
    p = screen.p
    p.solver = provider
    p.grasps = {x["id"]: x for x in candidates}
    p.registrations = {x["binding"]["identity"]["object_id"]: x["binding"] for x in candidates}
    start = perf_counter_ns()
    parts, verdict = screen.assess(segments)
    return dict(candidate_ids=list(p.grasps), trajectory_sha256=digest(segments),
                stages=[s["label"] for s in segments], elapsed_ms=(perf_counter_ns()-start)/1e6,
                body_preview=verdict, knots=[len(x[0]) for x in parts],
                missing=["registered_environment", "visibility", "active_grip", "physical_support"],
                motion_authorized=False)


def phases(candidates):
    return [dict(label=k, seconds=seconds, **{c["side"]: dict(candidate=c["id"], stage=k) for c in candidates})
            for k, seconds in (("pregrasp", 1.12), ("grasp", .72), ("squeeze", .36))]


def run(root, allow, oven):
    from .solver import install_paths, arms, scene_for
    from .history import percentile
    factory = install_paths(allow, oven)
    from lab.arm_screen import Screen
    provider = factory(allow/"hands", root/"arms")
    rows = read(root/"public-inputs.json")
    decl, axes = read(root/"robot-only.json"), read(root/"oven-static-axes.json")
    results = []
    for row in rows:
        obs = row["observation"]
        shoulders = arms(obs, decl, axes)
        screen = Screen(obs["robot"], None)
        check(screen.model.nu == 0 and screen.model.nq == 58, "robot_only")
        by_side = {}
        for args in row["options"]:
            name = args["object_id"]
            if name == "cup" and row["name"] != "cup_view":
                continue
            if name != "chair_upper" and args["grasp_type"] not in ("tripod", "tip_pinch"):
                continue
            req = dict(args, observation_id=obs["vision"]["frame_id"])
            scene, normal = scene_for(provider, obs, req, shoulders, allow, oven)
            batch = provider.generate(normal, scene)
            for c in batch.get("candidates", []):
                check(provider.verify(c, scene.binding, request=normal)["status"] == "verified",
                      "bad_archive")
                by_side.setdefault(c["side"], []).append(c)
        if row["name"] == "grip_view":
            combos = [(a, b) for a in by_side.get("left", []) for b in by_side.get("right", [])]
        else:
            combos = [(item,) for group in by_side.values() for item in group]
        for group in combos:
            steps = phases(group)
            if row["name"] == "cup_view":
                steps.append(dict(label="lift", seconds=.62, right=dict(delta_m=[0., 0., .07])))
            elif row["name"] == "paired_view":
                world = pose(group[0]["binding"]["world_T_object"])
                pivot = world[:3, :3] @ [.0235, .3825, 0.] + world[:3, 3]
                for i in range(4):
                    steps.append(dict(label="hinge"+str(i), seconds=.72, left=dict(
                        rotvec=(world[:3, 2]*(-1.46/4)).tolist(), pivot_m=pivot.tolist())))
            out = _plan(screen, provider, group, steps)
            results.append(dict(input=row["name"], family=[c["grasp_type"] for c in group], **out))
    return dict(scope="robot_only_recorded_state_no_environment_screen", tests=results,
                robot_screens=len(results), timing_ms=percentile(r["elapsed_ms"] for r in results),
                full_environment_previews=0, physics_steps=0, exposures=0, robot_output=False,
                physical_acceptance=None, controls_modified=False)
