"""Read one optical exposure and its encoder-aligned starting pose. No active capture."""
from __future__ import annotations
from pathlib import Path
import json
import sys
import hashlib
import subprocess
import tarfile
import re
from copy import copy,deepcopy
from collections import Counter

import numpy as np

from agent_hand_v2.common import check, digest, fingerprint, pose
from agent_hand_v2.review.baseline import read
from agent_hand_v2.review.solver import install_paths,arms
from .distance import guarded


def prepare(folder, number, *,reference_only=False):
    from lab.oven_audit import archived
    from agent_hand_v2.review.history import receipts
    archived(folder)
    vault=read(folder/"vault.json")
    log=receipts(folder/"tools.json.gz")
    shutters=[i for i,r in enumerate(log) if r["skill"]=="observe"]
    check(0<number<len(shutters),"missing capture")
    i=shutters[number]
    j=shutters[number+1] if len(shutters)>number+1 else len(log)
    old=log[i-1]["output"]["observation"]["robot"]
    shot=log[i]
    v=shot["output"]["observation"]["vision"]
    stamp=round(v["frame_time_s"]*1.e9)
    check(v["source"]=="sam3_wapr_rgbd" and not v["stale"] and v["calibration"]=="current"
          and round(old["time_s"]*1.e9)==stamp==round(shot["start_s"]*1.e9)
          and v["frame_id"]==shot["output"]["observation_id"],"shutter association")
    if not reference_only:
        check(v["registered"]["cup"]["frame_id"]==v["frame_id"], "missing same-frame cup")
    info={k:v[k] for k in ("frame_id","frame_time_s","registered","stale","calibration","source","invalidated")}
    prefix=f"job/receipt/frames/view_{number:02d}/"
    keys=("camera.json","depth.npz","estimates.json","masks.npz","left-native.json","left-native.npz")
    identity=dict(run=folder.name, before=old, time_ns=stamp,frame_id=v["frame_id"],exposure=number,
                    release=fingerprint(folder/"release.json"),archive_sha256=vault["archive"]["sha256"],
                    files={prefix+k:vault["files"][prefix+k] for k in keys},
                    digests={k:vault["files"][k] for k in ("job/receipt/initial.json","job/receipt/trajectory.npz")})
    identity["stance_digests"]={k:v for k,v in vault["files"].items() if
                    k in {"job/receipt/nominal-stance.jsonl","job/receipt/unsent-stance.jsonl",
                          "job/receipt/palm-routes.jsonl","job/receipt/stance-hints.jsonl"} or
                    re.fullmatch(r"job/receipt/(?:nominal|unsent)-stance-[0-9]{4}\.npz",k)}
    identity["sweep_digests"]={k:v for k,v in vault["files"].items() if
                    k=="job/receipt/sweep-certificate.jsonl" or
                    re.fullmatch(r"job/receipt/robot-sweep-[0-9]{4}\.npz",k)}
    calls=[]
    patch=work=stance=None
    for k in range(i+1,j):
        r=log[k]
        if r["skill"]=="change_stance":
            stance=dict(sequence=k+1,args=r["args"],robot=log[k-1]["output"]["observation"]["robot"])
        if r["skill"] in ("move_bimanual","change_stance","hold"):
            break
        if r["skill"]=="register_support_surface" and r["output"].get("worktop"):
            patch=r["output"].get("patch")
            work=r["output"]["worktop"]
            check(work["frame_id"]==v["frame_id"],"stale support")
        if r["skill"] in ("generate_grasps","preview_bimanual"):
            calls.append(dict(sequence=k+1, skill=r["skill"], args=r["args"],offers=[c["id"]for c in r["output"].get("candidates",[])],goals=r["output"].get("goals",{}),idle_left=r["output"].get("goals",{}).get("left"),
                              robot=log[k-1]["output"]["observation"]["robot"]))
    robot=calls[0]["robot"] if calls else shot["output"]["observation"]["robot"]
    if not calls and stance:
        robot=stance["robot"]
    from .audit import preflights
    # Restrict input to previously recorded, measured robot geometry. No world truth,
    # future samples, native policy state, or terminal evaluation.
    for x in preflights(folder):
        if x["operation"]!="preview":continue
        event=next((a for a in calls if a["sequence"]==x["call"] and
                    a["args"].get("clearance_mode","direct")=="direct"),None)
        if event and x["frame"]==v["frame_id"] and x.get("body_samples"):
            event["assessed"]={k:x[k] for k in ("time_s","q","fk","base","wrist_fk","finger_read","held_goals","mounts")}
            event["assessed"]["samples"]=[z["knot_count"] for z in x["body_samples"]]
            event["assessed"]["trajectory"]=[z["trajectory"] for z in x["body_samples"]]
    # Both measured snapshots and the submitted reference metrics are on
    # the public robot. No task outcome, world pose or internal controller
    # state is forwarded into the offline planner.
    paired=[]
    for x in preflights(folder):
        if x["frame"]!=v["frame_id"] or not x.get("body_samples") or not i+1<=x["call"]-1<j:continue
        if any(step.get("candidate") for r in x["requested"] for step in (r.get("left",{}),r.get("right",{}))):continue
        key=x["call"]-1
        paired.append(dict({k:x[k]for k in ("operation","call","time_s","q","fk","base","wrist_fk",
                      "finger_read","held_goals","mounts","requested","request_sha256","frame","action",
                      "body_samples","feasible","issues","separation")},
                      robot=log[key-1]["output"]["observation"]["robot"],
                      planning_input=x.get("planning_input"),sampling=x.get("sampling"),
                      solver_review=x.get("solver_review")))
    return dict(identity=identity,worktop=work,patch=patch,calls=calls,stance=stance,paired=paired,
                observation=dict(robot=robot,vision=info), receipt=fingerprint(folder/"tools.json.gz"))


def load(root, allow, identity):
    archive=allow.parent/"rsi3-oven-evidence-20261227"/(identity["run"]+".tar.gz")
    check(archive.resolve()==archive and fingerprint(archive)==identity["archive_sha256"],"archive")
    folder=root/f'view_{identity["exposure"]:02d}'
    folder.mkdir()
    with tarfile.open(archive,"r:gz") as stream:
        for key, sha in identity["files"].items():
            check(key.startswith("job/receipt/frames/"+folder.name+"/") and key.count("/")==4,
                  "sensor source")
            member=stream.getmember(key)
            check(member.isfile() and member.size<16*2**20,"sensor file")
            blob=stream.extractfile(member).read()
            check(hashlib.sha256(blob).hexdigest()==sha,"wrong exposure")
            with (folder/key.split("/")[-1]).open("xb") as f:
                f.write(blob)
    raw=subprocess.check_output([sys.executable,"-ISB",str(root/"gyro-selector.py")],
              input=json.dumps({str(archive):identity}).encode(), timeout=45)
    g=json.loads(raw)[str(archive)]
    check(g["frame_id"]==identity["frame_id"] and g["gyro"],"missing gyro")
    return folder,g


def bind(root, allow, oven):
    import agent_hand_v2.review.recorded_scene as frame
    from .geometry import cad_screen
    factory=install_paths(allow,oven)
    d=read(root/"sensor-input.json")
    ident=d["identity"]
    check(re.fullmatch("r3-m86[0-9][0-9]-17203",ident["run"]), "unknown run")
    release=allow.parent/("onecode-mc23-r3"+ident["run"].split("-")[1])/"sources/sim25w"
    check(release.resolve()==release and fingerprint(release/"release.json")==ident["release"],"source")
    for name,pin in read(release/"release.json")["files"].items():
        if name.startswith("rsi_oven2/") and name.endswith(".py"):
            check(fingerprint(release/name)==pin and (release/name).resolve()==release/name,"changed planner")
    check("rsi_oven2" not in sys.modules,"mixed release")
    sys.path.insert(0,str(release))
    from lab import arm_screen
    from . import distance
    data=dict(stages=[d["observation"]["robot"]],worktop=d["worktop"])
    screen=cad_screen(root,oven,data,native=True)
    screen.planner.hulls=[guarded(arm_screen.ReviewedHull)(screen.planner.k,i,[],shoulders=True) for i in (0,1)]
    frame.load_exposure=load
    counts=frame.capture(root,allow,oven,screen,d,ident)
    declarations=read(root/"robot-only.json")
    axes=read(root/"oven-static-axes.json")
    lengths={o["name"].split("/")[-1]:float(np.linalg.norm(o["pos"]))
             for o in declarations["bodies"] if "parent" in o}
    def length(names):
        return sum(lengths["right_"+k+"_link"] for k in names)
    upper=length(("shoulder_roll","shoulder_yaw","elbow"))
    fore=length(("wrist_roll","wrist_pitch","wrist_yaw"))
    shoulders=arms(d["observation"],declarations,axes)
    return screen,d,counts,factory(allow/"hands",root/"solver"),upper,fore,shoulders


def exposure_metrics(screen,d):
    from rsi_oven2 import palm_geometry as kernel
    p=screen.p
    w=p.workspace
    view=w.visibility
    report={}
    for source,robot in (("shutter", d["identity"]["before"]),("measurement",d["observation"]["robot"])):
        screen.robot=robot
        q=screen.body()
        w.ik.poses(q)
        raw=w.sample(w.ik.scratch)
        row={}
        for side in ("left","right"):
            groups={}
            for group in ("hand","forearm","elbow"):
                boxes=raw[w.groups[side,group]]
                data=np.stack([boxes,boxes])
                pad=np.zeros((1,len(boxes)))
                gap=view.gap(data,pad,measured=boxes)
                hits=[]
                for i,box in enumerate(boxes):
                    ids=w.tree.query_ball_point(box.mean(0),np.linalg.norm(box.max(0)-box.min(0))+.006)
                    if not ids:continue
                    pts=w.tree.data[ids]
                    for point in pts[kernel._axis_gap(np.stack([box,box]),pts)<.004]:
                        mesh=w._mesh_gap(side,group,i,np.stack([box,box]),point)
                        if np.isfinite(mesh) and mesh<.004:
                            hits.append(dict(box=i,point=point.tolist(),mesh_axis_gap_mm=1000*mesh))
                groups[group]=dict(visibility=gap,close=len(hits),closest=sorted(hits,key=lambda x:x["mesh_axis_gap_mm"])[:3])
            row[side]=groups
        report[source]=row
    screen.robot=d["observation"]["robot"]
    return report


def run(root,allow,oven):
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    return dict(frame=counts,exposure_metrics=exposure_metrics(screen,d),motion_authorized=False,
                proposed_adjustment=review_clear_path(screen,d,provider,upper,fore,shoulders),
                physics_steps=0,new_frames=0,robot_output=False)

def review_clear_path(screen,d,provider,upper,fore,shoulders):
    """Check the lateral empty-hand branch at the preceding published pose only."""
    from agent_hand_v2.review.recorded_scene import assess
    from agent_hand_v2.common import rigid
    observed=next((r for r in d["calls"] if r["skill"]=="preview_bimanual" and
                   r.get("idle_left") and not any("left" in row for row in r["args"]["segments"])),None)
    if not observed:return []
    robot=observed["robot"]
    palm=pose(robot["hands"]["right"]["fk"])
    base=pose(robot["base_T"])
    local=(np.linalg.inv(base)@palm)[:3,3]
    room=-local[1]-.065
    axis=base[:3,:3]
    goal=observed["idle_left"]
    origins={"left":rigid(goal["xyz"],goal["xyzw"]),"right":palm}
    rows=[]
    if not (.122<local[0]<.285 and -.26<local[1]<-.088 and .087<local[2]<.255 and room>=.064):
        return []
    for retreat,h in ((.047,.015),(.066,.005),(.043,.032)):
        dy=min(room,np.sqrt(.098**2-retreat**2-h**2))
        v=np.array([-retreat,dy,h])
        turn=axis@np.array([0.,-np.arctan2(h,local[0]+.064),np.arctan2(dy,local[0]+.21)])
        seg=[dict(seconds=1.58,settle_s=.36,right=dict(use_measured=True,express="world",delta_m=(axis@v).tolist(),
                                                          rotvec=turn.tolist()))]
        screen.robot=robot
        try:
            result=assess(screen,seg,provider,None,shoulders,upper,fore,origins=origins)
        except (ValueError,KeyError,RuntimeError) as exc:
            result=dict(failure=str(exc))
        rows.append(dict(local_delta=v.tolist(),report=result,motion_authorized=False))
    screen.robot=d["observation"]["robot"]
    return rows
