"""Offline stance bearings using one frozen physical measurement and robot FK.

Only compare the lines of sight and necessary reach margins of an already
named hypothesis. No merged positions, simulated observations or plan approval.
"""
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation
from .nominal import solve,traces
from .transport import read
from .yaw_family import fit
from .view_direction import footprint
from agent_hand_v2.review.solver import arms


def run(root,allow,oven,*,travel=False):
    screen,d,note,engine,c,original,evaluate=solve(root,allow,oven)
    from rsi_agent_hand.common import frame
    from rsi_oven2.visibility import exposure_objects
    t=monotonic()
    p=screen.p
    ws=p.workspace
    view=ws.visibility
    reg=p.registrations["cup"]
    records=[]
    traces(screen,records)
    outcome=evaluate(original)
    hand=[r for r in records if r["side"]=="right" and r["link"]=="hand"]
    if len(hand)!=2:return dict(reason="unsupported approach",frame=note["frame"],physics_steps=0)
    state=screen.robot
    base=np.asarray(state["base_T"])
    palm=np.asarray(state["hands"]["right"]["fk"])
    shoulder=np.asarray(arms(dict(robot=state),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))["right"])
    span=c["evidence"]["reach_context"]
    mount=screen.mounts["right"]
    home=hand[0]["boxes"][0]
    ready=hand[0]["boxes"][-1]
    end=hand[-1]["boxes"][-1]
    origin=base[:3,3]
    exposure=footprint(view,home,stride=2)
    if exposure is None:return dict(frame=note["frame"],reason="starting field of view",physics_steps=0)
    mask=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    y,x=np.nonzero(mask&(view.depth>view.near)&~view.own)
    sensor=(np.column_stack([x,y,np.ones(len(y))])@np.linalg.inv(view.k).T)*view.depth[y,x,None]
    points=sensor@view.sensor[:3,:3].T+view.sensor[:3,3]
    target=np.asarray(reg["world_T_object"])
    local=(points-target[:3,3])@target[:3,:3]
    bounds=np.asarray(reg["profile"]["bounds"])
    keep=np.max(np.maximum(bounds[0]-local,local-bounds[1]),axis=1)<=.009
    points=points[keep]
    rows=[]
    options=[(.686,delta)for delta in (0.,-.04,-.08,-.12,-.16,-.20,-.24,-.27,.03,.065)]
    if travel:
        options=[(front,delta) for front in (.686,.692,.698,.704,.71)
                 for delta in (.0,-.045,-.07,-.09,-.115,-.14,-.16)]
    for front,delta in options:
        displacement=np.zeros(3)
        if travel:
            # Compare the changed commands at the observed counter bearing;
            # actual gait odometry is not predicted or assumed in execution.
            f=base[:2,0]/np.linalg.norm(base[:2,0])
            n=np.array([-f[1],f[0]])
            cross=np.sqrt(.844**2-front**2)-np.sqrt(.844**2-.686**2)
            displacement[:2]=(front-.686)*f+cross*n
        a=Rotation.from_rotvec([0.,0.,-delta]).as_matrix()
        def rot(q):return (q-origin-displacement)@a.T+origin
        entry=footprint(view,rot(ready),stride=2)
        closing=footprint(view,rot(end),stride=2)
        relative=target.copy()
        relative[:3,3]=rot(target[:3,3])
        relative[:3,:3]=a@target[:3,:3]
        ray=(rot(points)-view.sensor[:3,3])@view.sensor[:3,:3]
        pix=np.rint((ray@view.k[:2].T)/ray[:,2,None]).astype(int)
        valid=(pix>=0).all(1)&(pix<view.depth.shape[::-1]).all(1)&(ray[:,2]>view.near)
        u,w=pix[valid].T
        foreground=view.own[w,u]&(view.depth[w,u]<ray[valid,2])
        transported=relative.copy()
        transported[2,3]+=.093
        geom=fit(frame(c["squeeze"][-1]),relative,[transported],shoulder,
               span["upper_m"],span["fore_m"],mount,base,palm)
        def conflict(other):
            return int(np.sum((exposure[0]>0)&(other[0]>0)))if other is not None else None
        obs=relative[:3,3]-origin
        rows.append(dict(advance_m=front,relative_shift=displacement.tolist(),yaw_relative_rad=delta,tip_shadow=conflict(closing),opening_shadow=conflict(entry),
                body_in_front=int(foreground.sum()),observed_surface=len(points),projected_outside=int((~valid).sum()),
                cup_local=(base[:3,:3].T@obs).tolist(),shoulder_distance_m=float(np.linalg.norm(relative[:3,3]-shoulder)),
                geometry=geom))
    return dict(frame=note["frame"],metrics=rows,elapsed_s=monotonic()-t,original=outcome["issues"],
         scope="frozen_bearing_geometry_only",physics_steps=0,robot_output=False,motion_authorized=False)


def adjusted(root,allow,oven):return run(root,allow,oven,travel=True)
