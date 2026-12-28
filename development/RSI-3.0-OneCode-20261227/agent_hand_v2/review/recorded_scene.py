"""Advisory preflight from a single closed RGB-D exposure and the robot-only chain.

The algorithm receives the recorded depth and registrations, public wrist feedback
and geometry. It never imports an archived OneCode or a dynamic world. No score input.
"""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace as NS
import io
import sys
import tarfile
import json
import subprocess
import hashlib

import numpy as np

from ..common import check, digest, fingerprint
from .baseline import read
from .fresh import FOLDER


def package_frame(add, folder=FOLDER):
    from lab.shutter_samples import SELECTOR
    from .history import receipts
    vault = read(folder/"vault.json")
    shots = receipts(folder/"tools.json.gz")
    index = 10
    shot = shots[index]
    old = shots[index-1]["output"]["observation"]["robot"]
    vision = shot["output"]["observation"]["vision"]
    t = round(vision["frame_time_s"]*1e9)
    check(shot["skill"] == "observe" and t == round(old["time_s"]*1e9) ==
          round(shot["start_s"]*1e9), "exposure_alignment")
    source = vault["archive"]
    prefix = "job/receipt/frames/view_03/"
    names = ("camera.json", "depth.npz", "estimates.json", "masks.npz", "left-native.json", "left-native.npz")
    info = dict(run=folder.name, before=old, time_ns=t, frame_id=vision["frame_id"], release=fingerprint(folder/"release.json"),
                archive_sha256=source["sha256"], files={prefix+k:vault["files"][prefix+k] for k in names},
                digests={k:vault["files"][k] for k in ("job/receipt/initial.json", "job/receipt/trajectory.npz")})
    add("gyro-selector.py", SELECTOR.encode())
    add("frame-identity.json",json.dumps(info,allow_nan=False).encode())


def mount(root, allow):
    frame = read(root/"frame-identity.json")
    check(frame["run"] in ("r3-m8202-17203","r3-m8203-17203"), "unknown_development_run")
    release = allow.parent/("onecode-mc23-r3"+frame["run"].split("-")[1])/"sources/sim25w"
    check(release.resolve() == release and fingerprint(release/"release.json") == frame["release"],
          "recorded_release")
    for name, checksum in read(release/"release.json")["files"].items():
        if name.startswith("rsi_oven2/") and name.endswith(".py"):
            file = release/name
            check(file.resolve() == file and fingerprint(file) == checksum, "planner_drift")
    check("rsi_oven2" not in sys.modules, "preloaded_planner")
    sys.path.insert(0,str(release))
    return frame


def load_exposure(root, allow, identity):
    archive = allow.parent/"rsi3-oven-evidence-20261227"/(identity["run"]+".tar.gz")
    check(archive.resolve() == archive and fingerprint(archive) == identity["archive_sha256"],
          "archive_identity")
    folder = root/"view_03"
    folder.mkdir()
    with tarfile.open(archive,"r:gz") as bundle:
        for name, expected in identity["files"].items():
            check(name.startswith("job/receipt/frames/view_03/") and name.count("/")==4, "unknown_frame")
            member = bundle.getmember(name)
            check(member.isfile() and member.size < 16*2**20, "oversize_measurement")
            blob = bundle.extractfile(member).read()
            check(hashlib.sha256(blob).hexdigest()==expected, "exposure_digest")
            with (folder/name.split("/")[-1]).open("xb") as dst:
                dst.write(blob)
    # Use the original sealed shutter-time selector. Only time and the three
    # public gyro channels are returned from the owner's archive.
    result = subprocess.check_output([sys.executable, "-ISB", str(root/"gyro-selector.py")],
            input=json.dumps({str(archive):identity}).encode(), timeout=30)
    gyro = json.loads(result)[str(archive)]
    check(gyro["frame_id"] == identity["frame_id"] and gyro["gyro"], "missing_shutter_data")
    return folder, gyro


def capture(root, allow, oven, screen, data, identity):
    from rsi_oven2.probe import Workspace
    from rsi_vision.insight9 import camera_config, Registration
    from rsi_oven2.native_grid import reconcile
    from rsi_oven2.manipulation import profile_regions
    from .solver import arms

    folder, gyro = load_exposure(root, allow, identity)
    sensor = read(folder/"estimates.json")
    v = data["observation"]["vision"]
    frame = v["frame_id"]
    check(v["calibration"] == "current" and not v["stale"] and frame==identity["frame_id"], "stale")
    item = v["registered"]["cup"]
    label = item["instance_id"]
    a = np.array(sensor["landmarks"][label]["raw"])
    b = np.array(sensor["estimates"][label]["raw"])
    check(np.array_equal(b,item["world_T_object"]) and np.array_equal(a[:3,:3],b[:3,:3]),
          "registration_changed")
    offset = b[:3,3]-a[:3,3]+np.asarray(sensor["calibration"]["bias"])
    p = screen.p
    p.frame, p.latest, p.registrations = frame,v,deepcopy(v["registered"])
    for reg in p.registrations.values():
        reg["regions"] = profile_regions(reg["profile"])
    p.planes = {"cup":data["patch"]}
    p.image, p.base, p.m = folder/"rgb.png", oven, screen.model
    p.device = NS(age_ns=gyro["age_ns"])
    p.ep = NS(readout=lambda x:x+offset, skew_ns=lambda _:0)
    p.walker.e = NS(base=np.arange(6))
    p.seen = [None]*3
    p.states = [np.r_[s*1.e-9,np.full(p.m.nq+3,np.nan),x,y,z] for s,x,y,z in gyro["gyro"]]
    p.controller = screen.planner
    for h in p.host.hands.values():
        h.active_rows = [h.profile.names.index(j) for j in h.profile.active]
    initial, screen.robot = screen.robot, identity["before"]
    w = Workspace(screen.planner.k)
    p.workspace = w
    w.capture(p,screen.body(),[g["instance_id"] for g in p.registrations.values() if g["frame_id"]==frame])
    screen.robot = initial
    with np.load(folder/"left-native.npz",allow_pickle=False) as left, np.load(folder/"depth.npz",allow_pickle=False) as rgb:
        row = read(folder/"left-native.json")
        check(hashlib.sha256(left["z"].tobytes()).hexdigest() == row["raw_sha256"] and
              row["frame_id"] == frame and row["depth_time_ns"] == row["rgb_time_ns"] == identity["time_ns"],
              "left_image")
        z, counts = reconcile(left["z"],rgb["z"],w.visibility.depth,Registration(camera_config()))
        check(all(counts[k]==row[k] for k in counts), "different_sensor_registration")
        w.visibility.depth = z
    check(not w.visibility.error and w.frame == frame, "visibility_unavailable")
    return dict(frame_id=frame, depth_points=int(w.tree.n), shutter_ns=identity["time_ns"],
                gyro_samples=len(gyro["gyro"]), left=counts, fresh_exposures=0)


def assess(screen, rows, engine, c, shoulders, upper, fore, *, origins=None):
    from rsi_oven2.b74 import Manipulation
    from rsi_oven2.separation import inspect_free_start
    from rsi_sim2real.paired_reach import inspect
    from time import perf_counter_ns

    start = perf_counter_ns()
    p = screen.p
    p.grasps = {c["id"]:c} if c else {}
    p.diagnostic_intents = {c["id"]:c["constraints"]["contact_intent"]} if c else {}
    p.solver = engine
    p.walker.native = NS(tracking=NS(span=NS(upper_from_pitch=[upper]*2,fore=[fore]*2)))
    p.records = lambda:dict(base=np.array(screen.robot["base_T"]),
            palms={s:np.array(h["fk"]) for s,h in screen.robot["hands"].items()},
            shoulders={s:np.asarray(x) for s,x in shoulders.items()})
    p.arm_advice = lambda side, pose, rec:Manipulation.arm_advice(p,side,pose,rec)
    checked, bindings = Manipulation.bound_segments(p, deepcopy(rows))
    p.workspace.start = screen.body()
    if origins is None:
        parts, _ = screen.assess(checked, mount="cad")
    else:
        # A free omitted side still has a world-space target left by the prior
        # stance. Use its *published* goal; do not turn measured FK into a new goal.
        for side, hand in screen.robot["hands"].items():
            actual = np.linalg.inv(hand["wrist_fk"]) @ np.asarray(hand["fk"])
            check(np.allclose(actual, screen.mounts[side], atol=1e-6,rtol=0), "mount_mismatch")
            screen.planner.mount[side] = screen.mounts[side].copy()
        screen.planner.solved = screen.body()
        parts = screen.planner.plan(checked, screen.robot, screen.body(), screen.edge, origins=origins)
    summary = inspect_free_start(inspect,p.m,screen.planner.hulls,screen.body(),checked,screen.robot,parts)
    Manipulation.assess_arm_path(p,checked,parts,set(),summary)
    p.workspace.assess(p,checked,parts,bindings,summary)
    env = summary["environment"]
    details = env.get("inspection") or []
    vis = env.get("visibility") or {}
    visibility_detail = []
    for detail in details:
        if detail.get("stage") != "visibility":
            continue
        for index, entry in enumerate(detail.get("intervals", [])):
            gap = entry.get("first_gap")
            visibility_detail.append(dict(side=detail["side"], segment=detail["segment"],
                    section=entry.get("phase",entry.get("interval",index)),
                    first_gap=None if not gap else dict(part=gap.get("part"), reason=gap["raw"]["reason"],
                      raw_interval=gap.get("raw_interval"), lens=gap["raw"]["lens"])))
    return dict(feasible=summary["feasible"], issues=summary["issues"], separation=summary.get("wrist_separation"),
                visibility_evidence=visibility_detail, motion_type=vis.get("motion"),
                trajectory_digest=digest(rows), clearance_mm=summary.get("robot_gap_under_5mm"),
                tilt_margin_deg=summary.get("tilt_margin_deg"), wrist_mm=summary.get("wrist_mm"),
                arm_issues=summary["arm_issues"][:5], contact_checks=len(details),
                hits=env["hits"][:6], visibility=vis.get("status"), visibility_required=vis.get("required"),
                gaps=vis.get("gaps",[])[:4], stale=env["stale"], depth_points=env["depth_points"],
                side="right", elapsed_ms=(perf_counter_ns()-start)/1e6, motion_authorized=False)


def compare(screen, original, candidates, engine, upper, fore, decl, axes):
    from .solver import arms
    from ..routes import free_arm_options
    reference = []
    initial = screen.robot
    for call in original["calls"]:
        screen.robot = call["observation"]["robot"]
        shoulders = arms(call["observation"],decl,axes)
        proof = assess(screen,call["segments"],engine,None,shoulders,upper,fore)
        reference.append(dict(sequence=call["sequence"], **proof))
    screen.robot = initial
    shoulders = arms(original["observation"],decl,axes)
    new = []
    for group in candidates:
        c = group["representative"]
        rows=[dict(seconds=1.12, right=dict(candidate=c["id"],stage="pregrasp")),
              dict(seconds=.88, settle_s=.28, right=dict(candidate=c["id"],stage="squeeze"))]
        options = free_arm_options(rows, measured=initial, free_side="left", role="free", segment_index=0,
                                   offsets_m=[.03], max_displacement_m=.03)
        for offset, path in [(0.,rows),(.03,options[0]["segments"])]:
            proof = assess(screen,path,engine,c,shoulders,upper,fore)
            new.append(dict(candidate_id=c["id"], trajectory_key=group["key"], offset_m=offset, **proof))
    return dict(original=reference, candidate_paths=new, input_source=original["source"],
                motion_authorized=False, scope="single_frame_offline_approach_only")

def compare_empty(screen, original, engine, upper, fore, decl, axes):
    """Test new non-contact alternatives against the final observed start, never the simulation state."""
    from ..routes import bracket_empty
    from .solver import arms
    from rsi3_harness.arm_clearance_hint import _validate
    commands = {r["sequence"]:r for r in original["calls"]}
    last = commands[max(commands)]
    obs = last["observation"]
    screen.robot = obs["robot"]
    shoulder = arms(obs, decl, axes)
    results = []
    # Two free references with different clearance constraints, never spliced physical actions.
    for a,b in ((14,19),(16,23),(17,21)):
        one,two = [commands[n]["segments"][0] for n in (a,b)]
        check("left" not in one and "left" not in two, "not_single_hand")
        items = bracket_empty(one["right"], two["right"], side="right", fractions=[.5,.25,.75],
                              seconds=max(one["seconds"], two["seconds"]),
                              settle_s=max(one["settle_s"], two["settle_s"]))
        for option in items:
            path = option["segments"]
            check(_validate(obs,path,original["worktop"]) is None, "not_a_valid_empty_hand_start")
            verdict = assess(screen,path,engine,None,shoulder,upper,fore)
            results.append(dict(origin_sequences=[a,b], fraction=option["fraction"],
                                displacement_m=path[0]["right"]["delta_m"], **verdict))
    return dict(input_source=original["source"], reference_state_sha256=digest(obs["robot"]),
                hypotheses=results, attempted=len(results), camera_exposures=0,
                contact_approval=False, motion_authorized=False,
                scope="recorded_noncontact_only_no_new_observation")

def assess_retreat(screen, original, engine, upper, fore, decl, axes, *, turn=False):
    from ..routes import retract_options
    from .solver import arms
    from rsi3_harness.arm_clearance_hint import _validate
    obs = original["calls"][-1]["observation"]
    screen.robot = obs["robot"]
    shoulders = arms(obs, decl, axes)
    proposals = retract_options(screen.robot, "right", shoulder_m=shoulders["right"], role="free",
                 travel_m=.085, fractions=[[-x,y,z] for x in (.3,.7) for y in (.25,.5,.75) for z in (.45,.85)],
                 seconds=1.4, settle_s=.38)
    rows = []
    if turn:
        from ..routes import wrist_variations
        # Investigate the two distinct measured failure classes at constant travel.
        proposals = [option for candidate in proposals if candidate["intended_direction"] in
                     ([-.3,.5,.45],[-.3,.25,.85]) for option in wrist_variations(candidate, screen.robot,
                     [(axis,t) for t in (.22,-.22,.4,-.4) for axis in ("x","z","y")])]
    for proposal in proposals:
        path = proposal["segments"]
        check(_validate(obs,path,original["worktop"]) is None, "current_empty_hand_required")
        proof = assess(screen,path,engine,None,shoulders,upper,fore)
        rows.append(dict(direction=proposal["intended_direction"], public_request=path,
                         axis=proposal.get("axis_in_hand"), angle_rad=proposal.get("angle_rad"), **proof))
        if turn and sum(item["feasible"] is True for item in rows) >= 2:
            break
    return dict(input_source=original["source"], state_sha256=digest(obs["robot"]),
               scope="fixed_fingers_single_frame_noncontact_retraction_study", hypotheses=rows,
               checked=len(rows), untested=len(proposals)-len(rows), kinematically_admissible=sum(h["feasible"] is True for h in rows),
               contact_permitted=False, motion_authorized=False, fresh_exposures=0)
