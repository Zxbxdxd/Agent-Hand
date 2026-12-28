"""Paired, one-frame analysis after the guarded trial. No new actions or captures."""
from collections import Counter
from time import perf_counter_ns
import numpy as np

from ..common import check, digest, fingerprint, pose, inv, rigid
from ..references import wrist_references
from .baseline import DATA, T, read
from .history import receipts, percentile
from .solver import install_paths, scene_for, arms

FOLDER = DATA/"agenthand-v2-20261227/simulation/r3-m8202-17203"


def input_data():
    rows = receipts(FOLDER/"tools.json.gz")
    calls = []
    surface = rows[11]["output"]
    worktop = surface["worktop"]
    observation = surface["observation"]
    frame = worktop["frame_id"]
    for i, row in enumerate(rows):
        if row["skill"] != "preview_bimanual" or i < 12:
            continue
        obs = rows[i-1]["output"]["observation"]
        check(obs["vision"]["frame_id"] == frame and obs["vision"]["stale"] is False and
              row["args"].get("clearance_mode","direct") == "direct", "current_direct_only")
        v = {k:obs["vision"][k] for k in ("frame_id","stale","calibration")}
        calls.append(dict(sequence=i+1, observation=dict(vision=v, robot=obs["robot"],
                          time_s=obs["robot"]["time_s"]), segments=row["args"]["segments"]))
    check(frame == observation["vision"]["frame_id"] and len(calls) == 10, "unexpected_trial_history")
    projection = {k:observation["vision"][k] for k in
                  ("frame_id","frame_time_s","stale","calibration","source","registered","invalidated")}
    check(surface["observation_id"] == projection["frame_id"] == surface["frame_id"] == frame,
          "different_support_capture")
    return dict(source=fingerprint(FOLDER/"tools.json.gz"), worktop=worktop, patch=surface["patch"],
                observation=dict(robot=observation["robot"], vision=projection), calls=calls)


def run(root, allow, oven, *, variant=False, expanded=False, depth=False, empty=False, retreat=False, turn=False):
    from .arm_review import _plan, phases
    from ..preview import screen_geometry
    provider = install_paths(allow, oven)(allow/"hands", root/"fresh")
    if depth:
        from .recorded_scene import capture, compare, mount as select_release
        identity = select_release(root, allow)
    from lab.arm_screen import Screen
    from rsi_oven2.palm_geometry import arm_geometry, pose_advice
    from scipy.spatial.transform import Rotation
    d = read(root/"fresh.json")
    observation = d["observation"]
    screen = Screen(observation["robot"], d["worktop"])
    check(screen.model.nu == 0 and screen.model.nq == 58, "robot-only screen expected")
    tests = []
    engine = provider
    if variant:
        from ..synthesis import ReachProvider
        from .baseline import SOLVER
        from ..common import Budget
        engine = ReachProvider(provider, root/"v2", solver_sha256=SOLVER)
    for item in ([] if variant else d["calls"]):
        reply = screen_geometry(arms=dict(screen=screen, observation=item["observation"],
                     segments=item["segments"], worktop=d["worktop"]))["arms"]
        tests.append(dict(sequence=item["sequence"], request=digest(item["segments"]), hint=reply))
    decl = read(root/"robot-only.json")
    axes = read(root/"oven-static-axes.json")
    shoulders = arms(observation, decl, axes)
    lengths = {b["name"].split("/")[-1]: float(np.linalg.norm(b["pos"])) for b in decl["bodies"] if "parent" in b}
    side = "right"
    def length(names):
        return sum(lengths[side+"_"+k+"_link"] for k in names)
    upper, fore = length(("shoulder_roll","shoulder_yaw","elbow")), length(("wrist_roll","wrist_pitch","wrist_yaw"))
    h = observation["robot"]["hands"][side]
    mount = inv(pose(h["wrist_fk"])) @ pose(h["fk"])
    reg = observation["vision"]["registered"]["cup"]
    low, high = np.array(reg["profile"]["bounds"])
    mid = (low+high)*.5
    mid[2] += .23*(high-low)[2]
    directions = wrist_references(shoulders[side], reg["world_T_object"], side, center_object_m=mid.tolist(),
                                  up_world=[0,0,1], headings=[.15,.38,.61], rolls=[-.55,0.,.55])
    rows = []
    screen.robot = observation["robot"]
    choices = {}
    begin = perf_counter_ns()
    for j, ref in enumerate([] if empty else directions):
        args = dict(object_id="cup", side=side, object_region="upper", intent="grasp",
                    observation_id=reg["observation_id"], grasp_type=("tip_pinch" if j%3==0 else "tripod"),
                    grip_reference=ref, contact_intent=dict(role="lift",loads=["gravity"]),
                    budget=dict(starts=12, iterations=42, max_candidates=5, timeout_ms=10000))
        scene, normalized = scene_for(provider, observation, args, shoulders, allow, oven,
                                      patch=d["patch"])
        if variant:
            forecast = pose(reg["world_T_object"])
            forecast[2,3] += .07
            response = engine.generate(normalized, scene, Budget(args["budget"]["timeout_ms"]),
                  wrist_T_palm=mount.tolist(), upper_m=upper, fore_m=fore,
                  world_object_path=[forecast.tolist()])
        else:
            response = engine.generate(normalized, scene)
        entry = dict(request=args, status=response["status"], reason=response.get("reason"),
                     solve_ms=response.get("solve_ms",response.get("elapsed_ms")), failures=response.get("failures") if variant else None, candidates=[])
        for c in response.get("candidates", []):
            check(engine.verify(c, scene.binding, request=normalized)["status"] == "verified", "archive")
            point = c["grasp"][-1]
            palm = pose(reg["world_T_object"]) @ rigid(point["position_in_object_m"],
                                                       point["orientation_in_object_xyzw"])
            target = dict(xyz=palm[:3, 3].tolist(), xyzw=Rotation.from_matrix(palm[:3, :3]).as_quat().tolist())
            fit = pose_advice(arm_geometry(target, shoulders[side], mount, upper, fore, observation["robot"]["base_T"]))
            entry["candidates"].append(dict(id=c["id"], fit=fit, contacts=[z["digit"] for z in c["contacts"]],
                range_m=c["preview"].get("wrist_range"), generator=c["version"]))
            if not fit["flags"]:
                choices[c["id"]] = c
        rows.append(entry)
    from ..routes import representatives, free_arm_options
    paths, alternate = [], []
    distinct = representatives(choices.values())
    if depth:
        exposure = capture(root, allow, oven, screen, d, identity)
        if retreat:
            from .recorded_scene import assess_retreat
            checked = assess_retreat(screen, d, engine, upper, fore, decl, axes, turn=turn)
        elif empty:
            from .recorded_scene import compare_empty
            checked = compare_empty(screen, d, engine, upper, fore, decl, axes)
        else:
            checked = compare(screen, d, distinct[:3], engine, upper, fore, decl, axes)
        return dict(checked, exposure=exposure, physics_steps=0, model_called=False, robot_output=False)
    for group in distinct[:12 if expanded else 3]:
        c = group["representative"]
        steps = phases([c])
        steps.append(dict(label="lift", seconds=.62, right=dict(delta_m=[0.,0.,.07])))
        check_result = _plan(screen,engine,[c],steps)
        check_result.update(trajectory_key=group["key"], other_hypothesis_ids=group["equivalents"])
        paths.append(check_result)
        first = check_result["body_preview"].get("first_pair")
        if (expanded and first and len(alternate) < 12 and
                any(k.startswith("left_") for k in first["links"])):
            options = free_arm_options(steps, measured=observation["robot"], free_side="left",
                             role="free", segment_index=0, offsets_m=[.03,.06,.09], max_displacement_m=.09)
            for opt in options:
                suggestion = _plan(screen,engine,[c],opt["segments"])
                alternate.append(dict(offset_m=opt["offset_m"], first_conflict=first, **suggestion))
    return dict(scope="isolated_public_post_run_geometry", unique_paths=len(distinct),
                free_arm_hypotheses=alternate, reach_objective=variant, sensor_capture_count=0,
                receipt=d["source"], frame_id=reg["frame_id"], prior_requests=tests, limited_replan=rows,
                reach_pass=len(choices), solve_and_screen_ms=(perf_counter_ns()-begin)/1e6,
                nominal_paths=paths, full_approvals=0, physics_steps=0, robot_output=False,
                motion_authorized=False, hypothetical_only=True)


def reconcile(data):
    old = receipts(FOLDER/"tools.json.gz")
    check(data["receipt"] == fingerprint(FOLDER/"tools.json.gz"), "request_origin")
    pairs = Counter()
    timings = []
    for record in data["prior_requests"]:
        row = old[record["sequence"]-1]
        check(digest(row["args"]["segments"]) == record["request"], "changed_path")
        actual = row["output"]["assessment"]
        hint = record["hint"]
        expected = "body_clearance" in actual["issues"]
        pairs[("body/" if expected else "other/")+hint["status"]] += 1
        timings.append(1000*hint["elapsed_s"])
    candidates = [c for row in data["limited_replan"] for c in row["candidates"]]
    best = min((x["fit"]["wrist_reach_fraction"] for x in candidates), default=None)
    return dict(preflight_comparison=pairs, preflight_time_ms=percentile(timings),
                new_local_candidates=len(candidates), new_requests=len(data["limited_replan"]),
                best_reach_fraction=best, reach_pass=data["reach_pass"], full_approvals=0)
