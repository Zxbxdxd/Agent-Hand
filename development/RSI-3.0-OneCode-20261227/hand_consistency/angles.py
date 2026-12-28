"""Necessary rotational aperture study, applied to individual registered V2 solutions.

Yaw here is an offline hypothesis on an axial CAD. It cannot inherit a grasp
ID, force closure, support approval, preflight, or an execution permission.
"""
from time import monotonic
import math
import numpy as np
from scipy.spatial.transform import Rotation

from .sensors import bind
from .catalog import distinct
from . import rays
from agent_hand_v2.common import pose


from .geometry_projection import limits


def run(root,allow,oven,*,hypothesis=0.):
    from agent_hand_v2.common import check
    screen,d,frame,provider,upper,fore,shoulder=bind(root,allow,oven)
    from rsi_oven2.entry_geometry import HandCloud
    from rsi_oven2.palm_geometry import arm_geometry,pose_advice
    from rsi_oven2.visibility import exposure_objects
    from rsi_agent_hand.common import frame as pose_of
    start=monotonic()
    hand="right"
    h=provider.hands[hand]
    p=screen.p
    ws=p.workspace
    view=ws.visibility
    shape=HandCloud(h,ws)
    mask=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    reg=p.registrations["cup"]
    obs=d["observation"]
    base=pose(obs["robot"]["base_T"])
    robot=obs["robot"]["hands"][hand]
    palm=pose(robot["fk"])
    mount=np.linalg.inv(robot["wrist_fk"])@palm
    # Offline only. Shift a proposed shoulder position in the yaw plane.
    # Retain the original camera; this does not predict the new observation.
    if hypothesis:
        axis=base[:3,0].copy()
        axis[2]=0.
        shoulder["right"]=(np.array(shoulder["right"])+hypothesis*axis/np.linalg.norm(axis)).tolist()
    T=pose(reg["world_T_object"])
    engine,queries,solutions=distinct(screen,d,provider,upper,fore,shoulder,root,allow,oven,
                                      limit=29,subset=(0,1,2,3,5,8,11,13,14,16,18,24,26))
    ids=sorted(solutions,key=lambda x:max(x[0]["turn_deg"]))
    reports=[]
    for record,c in ids[:8]:
        if monotonic()>start+189:break
        parts=[]
        angle0=pose_of(c["squeeze"][-1])
        end=h.profile.vector(c["squeeze"][-1]["joints_rad"])
        blocks=shape.points(end)
        for degrees in np.arange(-85,86,5):
            rot=np.eye(4)
            rot[:3,:3]=Rotation.from_euler("z",degrees,degrees=True).as_matrix()
            world=T@rot@angle0
            angular=Rotation.from_matrix(world[:3,:3]@palm[:3,:3].T)
            turn=float(np.degrees(angular.magnitude()))
            arm={}
            reach={}
            feasible=True
            for key,dz in (("touch",0.),("up",.093)):
                cfrom=world[:3,3]+np.r_[0.,0.,dz]
                geometry=arm_geometry(dict(xyz=cfrom,xyzw=Rotation.from_matrix(world[:3,:3]).as_quat()),
                                        shoulder["right"],mount,upper,fore,base)
                arm[key]=geometry["wrist_reach_fraction"]
                if pose_advice(geometry)["flags"]:feasible=False
            if turn>105 or not feasible:continue
            result=limits(ws,view,blocks@world[:3,:3].T+world[:3,3],hand,mask)
            parts.append(dict(degrees=int(degrees),max_reach=max(arm.values()),turn=turn,metrics=result))
        baseline=limits(ws,view,blocks@(T@angle0)[:3,:3].T+(T@angle0)[:3,3],hand,mask)
        reports.append(dict(id=c["id"],request=record["offer"],turn=max(record["turn_deg"]),source=baseline,
                            sampled=len(parts),angles=parts))
    return dict(frame=frame,hypothesis_forward_m=hypothesis,approaches=reports,elapsed_s=monotonic()-start,scope="idealized_rotated_endpoints_only",
                motion_authorized=False,physics_steps=0,new_observations=0,robot_output=False)


def proposed(root,allow,oven):
    return run(root,allow,oven,hypothesis=.125)
