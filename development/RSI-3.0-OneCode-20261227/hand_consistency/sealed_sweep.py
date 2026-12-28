"""Read the exact nominal robot sweeps from the closed, signed A4 archive.

No robot motion or new planning is performed. This job compares the original
3-D strips against that same exposure, including all uncorroborated returns.
"""
from __future__ import annotations
import re
import io
import tarfile
import hashlib
import json
from time import monotonic
import numpy as np
from .sensors import bind
from . import columns,rays
from agent_hand_v2.common import fingerprint,check


def load(allow,identity,call):
    source=allow.parent/"rsi3-oven-evidence-20261227"/(identity["run"]+".tar.gz")
    check(source.resolve()==source and fingerprint(source)==identity["archive_sha256"],"archive changed")
    pins=identity["sweep_digests"]
    with tarfile.open(source,"r:gz") as src:
        def blob(name):
            member=src.getmember(name)
            check(name in pins and member.isfile() and member.size<=40*2**20,"expected evidence member")
            b=src.extractfile(member).read()
            check(hashlib.sha256(b).hexdigest()==pins[name],"evidence member changed")
            return b
        log=[json.loads(s)for s in blob("job/receipt/sweep-certificate.jsonl").splitlines()]
        records=[s for s in log if s["call"]==call and s["frame"]==identity["frame_id"]]
        check(len(records)==1 and "file" in records[0],"no unique archived reference")
        rec=records[0]
        check(not any(rec[k] for k in ("has_live_scene","motion_authorized","controller_written")) and
              rec["phase"]=="planned_reference_only" and re.fullmatch(r"robot-sweep-[0-9]{4}\.npz",rec["file"]),
              "wrong telemetry scope")
        f=blob("job/receipt/"+rec["file"])
        with np.load(io.BytesIO(f),allow_pickle=False) as result:
            check(set(result)==set(rec["arrays"]),"incomplete sweep index")
            arrays={}
            for k,v in rec["arrays"].items():
                data=result[k]
                check(np.isfinite(data).all() and list(data.shape)==v["shape"] and
                      hashlib.sha256(np.ascontiguousarray(data,dtype="<f8").tobytes()).hexdigest()==v["sha256"],
                      "reference identity "+k)
                arrays[k]=data
    return rec,arrays


def checked(root,allow,oven,*,last=False):
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    from rsi_oven2 import palm_geometry as geom
    p=screen.p
    ws=p.workspace
    search=reversed(d["calls"]) if last else d["calls"]
    target=next(c for c in search if c["skill"]=="preview_bimanual" and
              c["args"].get("clearance_mode","direct")=="direct" and
              any(seg.get("right",{}).get("candidate") for seg in c["args"]["segments"]))
    rec,arrays=load(allow,d["identity"],target["sequence"])
    n=rec["segments"]
    check(n==len(target["args"]["segments"])==len(target["assessed"]["samples"]),"incomplete preflight")
    for i in range(n):
        count=target["assessed"]["samples"][i]
        check(arrays["arm_"+str(i+1)].shape[0]==count,"wrong sample count")
        for tag in ("left","right"):
            for group in ("hand","forearm","elbow"):
                key=tag+"_"+group+"_"+str(i+1)
                check(arrays[key+"_boxes"].shape[0]==count+(i==0),"unbound segment")
    return screen,d,counts,rec,arrays,target


def run(root,allow,oven,*,last=False):
    screen,d,counts,rec,arrays,target=checked(root,allow,oven,last=last)
    from rsi_oven2 import palm_geometry as geom
    from rsi_oven2.visibility import exposure_objects
    from .geometry_projection import limits
    ws=screen.p.workspace
    p=screen.p
    view=ws.visibility
    own,matched=rays.shell_support(screen,d)
    mask=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    anchor=columns.opening_grid(view,arrays["right_hand_1_boxes"][0])
    started=monotonic()
    rows=[]
    for i in range(1,rec["segments"]+1):
        key="right_hand_"+str(i)
        boxes=arrays[key+"_boxes"]
        margin=np.maximum(geom._arc_margin(boxes),np.maximum(arrays[key+"_pivot"],arrays[key+"_fingers"]))
        raw=view.gap(boxes,margin,measured=boxes[0] if i==1 else None)
        n=len(boxes)-1
        ticks=sorted(set([0,1,2,3,4]+[int(round(n*j/20.)) for j in range(1,21)]))
        inspect=[]
        for index in ticks:
            if index>n:continue
            sample=columns.coverage(ws,"right",boxes[index],anchor if i==1 else {},(own,matched,mask))
            inspect.append(dict(index=index,summary=sample["totals"],example=sample["example"] if index in (0,1,n) else None))
        rows.append(dict(segment=i,intervals=n,reported=raw,examples=inspect))
    return dict(frame=counts,recorded_geometry=True,call=target["sequence"],file=rec["file"],
           measured_candidate=target["args"]["segments"][-1]["right"].get("candidate"),issues=rec["issues"],
           certificates=rec.get("certificates",[]),reports=rows,elapsed_s=monotonic()-started,
           samples_not_continuous=True,physics_steps=0,new_frames=0,motion_authorized=False)


def last_reference(root,allow,oven):return run(root,allow,oven,last=True)
