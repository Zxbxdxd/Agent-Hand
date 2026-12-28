"""Same-record re-plan after a bounded tangent hint. No physical step."""
from copy import deepcopy
from time import monotonic
import numpy as np
from .nominal import solve,traces
from .support_offset import proposal
from .tangent import refine
from .block_bounds import certify
from . import geometry_projection


def run(root,allow,oven):
    screen,d,note,engine,c,original,evaluate=solve(root,allow,oven)
    from rsi_oven2.palm_geometry import _box_axes
    from rsi_oven2.entry_geometry import HandCloud
    ws=screen.p.workspace
    reg=screen.p.registrations["cup"]
    prior=proposal(reg,d["patch"],ws.visibility.sensor[:3,3],limit=.009,reserve_fraction=.60)
    if not prior:raise ValueError("no supporting plane")
    active=engine.hands["right"]
    cloud=HandCloud(active,ws)
    path=[]
    traces(screen,path)
    cases=[]
    total=monotonic()
    examined=set()
    for width in (None,.00005,.0,.00015):
        path.clear()
        t=monotonic()
        hint=prior if width is None else refine(ws,reg,c,cloud,active,d["patch"],prior,.009,guard=width,allowed=1.5)
        row=dict(suggest=hint.get("tangent"),guard=width,elapsed_ms=1000.*(monotonic()-t))
        cases.append(row)
        token=tuple(hint["delta_m"])
        if token in examined:
            row["duplicate"]=True
            continue
        examined.add(token)
        parts=deepcopy(original)
        correction=np.asarray(token)-np.asarray(parts[-1]["right"].get("delta_m",[.0,.0,.0]))
        for step in parts:
            right=step["right"]
            offset=np.asarray(right.get("delta_m",[.0,.0,.0]))+correction
            right.update(express="world",delta_m=offset.tolist())
        response=evaluate(parts)
        row.update(issues=response["issues"],full_authorization=False,original_preview=response["feasible"],
               relative_input=correction.tolist(),geometry=[])
        for track in path:
            if track["side"]=="right" and track["link"]=="hand":
                review=certify(ws,ws.visibility,"right",track["boxes"],track["margin"],projection=geometry_projection,
                         axis=_box_axes,deadline=monotonic()+10.)
                row["geometry"].append({k:v for k,v in review.items() if k!="groups"})
    return dict(frame=note["frame"],candidate=note["original_id"],original=original,source=prior,results=cases,
           elapsed_s=monotonic()-total,scope="new_kinematic_previews_only",physics_steps=0,
           motion_authorized=False,robot_output=False)
