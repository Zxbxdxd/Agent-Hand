"""Explain preflight divergence using two actual robot states, one observation and no actuation."""
from __future__ import annotations

from math import degrees
import numpy as np

from ..common import angle, check, digest, fingerprint, inv, pose, rigid
from ..routes import retract_options, wrist_variations
from .baseline import DATA, read
from .history import receipts
from .solver import arms, install_paths

FOLDER = DATA/"agenthand-v2-20261227/simulation/r3-m8203-17203"


def inputs():
    log = receipts(FOLDER/"tools.json.gz")
    preview, attempt = log[13:15]
    check(preview["skill"] == "preview_bimanual" and attempt["skill"]=="move_bimanual"
          and preview["args"]["segments"] == attempt["args"]["segments"], "different_request")
    frames = [r["output"]["observation"] for r in log[12:14]]
    states = [item["robot"] for item in frames]
    v = frames[0]["vision"]
    check(v["stale"] is False and not frames[1]["vision"]["stale"] and v["frame_id"] ==
          frames[1]["vision"]["frame_id"] == log[11]["output"]["worktop"]["frame_id"], "stale_exposure")
    vision = {key:v[key] for key in ("frame_id","frame_time_s","registered","stale","calibration","source","invalidated")}
    return dict(observation=dict(robot=states[0],vision=vision), stages=states,
                source=fingerprint(FOLDER/"tools.json.gz"), proposal_origin=log[10]["output"]["observation"]["robot"], worktop=log[11]["output"]["worktop"],
                patch=log[11]["output"]["patch"], segments=attempt["args"]["segments"],
                left_goal=preview["output"]["goals"]["left"])


def run(root,allow,oven, *, anchored=False):
    from .recorded_scene import capture, mount, assess
    factory = install_paths(allow,oven)
    identity = mount(root, allow)
    from lab.arm_screen import Screen
    d = read(root/"fresh.json")
    a,b = d["stages"]
    screen = Screen(a, d["worktop"])
    check(screen.model.nu == 0, "no_dynamics")
    exposure = capture(root, allow, oven, screen, d, identity)
    decl = read(root/"robot-only.json")
    axes = read(root/"oven-static-axes.json")
    engine = factory(allow/"hands",root/"geom")
    lengths = {o["name"].split("/")[-1]:float(np.linalg.norm(o["pos"]))
               for o in decl["bodies"] if "parent" in o}
    def length(names):
        return sum(lengths["right_"+j+"_link"] for j in names)
    upper = length(("shoulder_roll","shoulder_yaw","elbow"))
    fore = length(("wrist_roll","wrist_pitch","wrist_yaw"))
    origin = d["proposal_origin"]
    first = arms(dict(robot=origin),decl,axes)
    moves = [dict(name="issued",segments=d["segments"])]
    lateral = retract_options(origin,"right",shoulder_m=first["right"],role="free",travel_m=.085,
              fractions=[[-.30,.25,.85],[-.30,.50,.45]],seconds=1.4,settle_s=.38)
    for i, option in enumerate(lateral):
        for proposal in wrist_variations(option,origin,[("y",x) for x in (.22,.30,.40)]):
            if i == 1 and proposal["angle_rad"] == .22:
                # This was the original request; check there is no numerical source drift.
                issued = moves[0]["segments"][0]["right"]
                rebuilt = proposal["segments"][0]["right"]
                check(all(np.linalg.norm(np.subtract(issued[k],rebuilt[k])) < 1e-12 for k in
                          ("rotvec","delta_m")), "request_reconstruction")
                continue
            moves.append(dict(name="direction-"+str(i)+"-angle-"+str(proposal["angle_rad"]),
                              segments=proposal["segments"]))
    left = d["left_goal"]
    target = rigid(left["xyz"],left["xyzw"])
    offset = inv(pose(a["hands"]["left"]["fk"])) @ target
    results = []
    for option in moves:
        screens = []
        analyses = []
        for robot in (a,b):
            screen.robot = robot
            shoulder = arms(dict(robot=robot),decl,axes)
            origins = ({"left":target,"right":pose(robot["hands"]["right"]["fk"])} if anchored else None)
            answer = assess(screen,option["segments"],engine,None,shoulder,upper,fore,origins=origins)
            screens.append(dict(answer, first_pair=(answer.get("separation") or {}).get("first_pair")))
            analyses.append(np.asarray(screen.planner.arm_knots)[:,screen.qpos].copy())
        difference = np.abs(analyses[0]-analyses[1])
        tick,j = (int(x) for x in np.unravel_index(difference.argmax(),difference.shape))
        results.append(dict(name=option["name"], previews=screens,
                 fixed_request_sha=digest(option["segments"]),
                 peak_planned_joint_change_rad=float(difference[tick,j]), sample=tick,
                 joint=axes["axes"][j]["joint_name"], context="two_measured_origins_same_request"))
    drift = {}
    for hand in ("left","right"):
        delta = inv(pose(a["hands"][hand]["fk"])) @ pose(b["hands"][hand]["fk"])
        drift[hand] = dict(mm=1000*float(np.linalg.norm(delta[:3,3])), deg=degrees(angle(delta)))
    return dict(scope="two_measured_states_offline_not_a_motion_replay", exposure=exposure, time_s=b["time_s"]-a["time_s"],
        peak_measured_joint_change_rad=float(np.max(np.abs(np.subtract(a["q_rad"], b["q_rad"])))),
        palm_drift=drift, anchored=anchored,
        left_goal_difference=dict(mm=1000*float(np.linalg.norm(offset[:3,3])),deg=degrees(angle(offset))),
        paired_results=results, motion_authorized=False, physics_steps=0, robot_output=False)
