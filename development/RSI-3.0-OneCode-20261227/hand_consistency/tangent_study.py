"""Probe small lateral wrist corrections on a sealed, non-executed closing trajectory.

Offsets are confined to the measured support plane, with the existing
total wrist and support spread budgets. Keep both nominal rejection and
hypothesis. No recalibration, rewriting registrations, or executing gestures.
"""
from __future__ import annotations
from time import monotonic
import numpy as np
from .sealed_sweep import checked
from .support_offset import proposal
from .geometry_projection import vertices,limits,intersect
from . import geometry_projection
from .block_bounds import certify


def options(reg,patch,viewer):
    spec=proposal(reg,patch,viewer,limit=.009,reserve_fraction=.6)
    if not spec:return
    center=np.asarray(reg["world_T_object"])
    normal=center[:3,:3]@patch["normal_object"]
    initial=np.asarray(spec["delta_m"])
    side=np.cross(normal,initial)
    if np.linalg.norm(side)<.001:return
    side=side/np.linalg.norm(side)
    flat=np.cross(side,normal)
    # Only small tangent changes. None of these represents an estimated
    # correction to the object pose or to the depth image.
    unit=min(float(patch['p90_m']),.001)
    for i,j in ((0,0),(1,0),(-1,0),(0,1),(0,-1),(2,0),(-2,0),(0,2),(.5,.5),(-.5,.5),
                (1,1),(-1,1),(1,-1),(-1,-1),(.5,0),(-.5,0),(1.5,0),(-1.5,0)):
        change=(i*side+j*flat)*unit
        extra=initial+change
        if np.linalg.norm(extra)>.009 or abs(change@normal)>1.e-8:continue
        yield dict(delta=extra.tolist(),basis=[i,j],horizontal_epsilon_m=unit,change=change.tolist(),
            total_mm=float(np.linalg.norm(extra))*1000.)


def run(root,allow,oven):
    screen,d,frame,rec,arrays,request=checked(root,allow,oven)
    from rsi_oven2.palm_geometry import _box_axes,_arc_margin
    from rsi_oven2.visibility import exposure_objects
    host=screen.p
    ws=host.workspace
    v=ws.visibility
    reg=host.registrations["cup"]
    mask=exposure_objects(host.image.parent,ws,host.registrations)["cup"]["mask"]
    key="right_hand_"+str(rec["segments"])
    boxes=arrays[key+"_boxes"]
    pad=np.maximum(_arc_margin(boxes),np.maximum(arrays[key+"_fingers"],arrays[key+"_pivot"]))
    actual=np.asarray(request["args"]["segments"][-1]["right"].get("delta_m",[0.,0.,0.]))
    forecasts=[]
    t=monotonic()
    for entry in options(reg,d["patch"],v.sensor[:3,3]):
        if monotonic()-t>108:break
        shifted=boxes[-1]+(np.array(entry["delta"])-actual)
        score=limits(ws,v,shifted,"right",mask)
        entry["diagnostic"]=score
        entry["cost"]=score["self_shadow"]+score["target_shadow"]+score["other"]+2000*score["outside"]
        forecasts.append(entry)
    shortlist=sorted(forecasts,key=lambda x:(x["cost"],np.linalg.norm(x["change"])))
    passed=0
    tested=0
    for index,item in enumerate(shortlist):
        if monotonic()-t>140.:break
        if item["cost"]>0 and item["basis"]!=[0,0]:continue
        if (passed>=4 or tested>=10) and item["basis"]!=[0,0]:continue
        trial=boxes+(np.asarray(item["delta"])-actual)
        certificate=certify(ws,v,"right",trial,pad,projection=geometry_projection,axis=_box_axes,deadline=monotonic()+9.)
        tested+=1
        item["closing"]={k:q for k,q in certificate.items() if k!="groups"}
        if certificate["certified"]:passed+=1
    return dict(frame=frame,call=request["sequence"],scope="recorded_close_only",unchanged=actual.tolist(),
       elapsed_s=monotonic()-t,forecast=shortlist,passed=passed,tested=tested,
       full_recheck_required=True,motion_authorized=False,physics_steps=0,robot_output=False)
