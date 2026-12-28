"""Fit a shorter wrist opening for the same terminal candidate and digits."""
import numpy as np
from .coherent import input_points


def start(c,reg,normal,eye,params):
    from rsi_agent_hand.common import frame
    wt=np.asarray(reg['world_T_object'])
    goal=frame(c['squeeze'][-1])
    before=frame(c["pregrasp"][-1])
    lift,transverse,fraction=params
    if not (.0<=lift<=.08 and abs(transverse)<=.05 and .0<=fraction<=1.):
        raise ValueError("unsupported entrance")
    optical=wt[:3,:3].T@(eye-wt[:3,3])-goal[:3,3]
    if np.linalg.norm(optical)<.12 or abs(np.linalg.norm(normal)-1.)>.01:
        raise ValueError("no approach basis")
    optical=optical/np.linalg.norm(optical)
    lateral=np.cross(normal,optical)
    if np.linalg.norm(lateral)<.05:raise ValueError("degenerate local bearing")
    relative=before[:3,3]-goal[:3,3]
    position=goal[:3,3]+lift*optical+transverse*lateral/np.linalg.norm(lateral)+fraction*relative
    seed=goal.copy()
    seed[:3,3]=position
    return seed


def fit(search,c,reg,source,wrist,patch,shoulder,limits,deadline,cloud,collision,seed,offset):
    inputs=input_points(c,reg,offset)
    moved=seed.copy()
    moved[:3,3]+=np.asarray(reg['world_T_object'])[:3,:3].T@np.asarray(offset)
    inputs['pregrasp'][-1]["position_in_object_m"]=moved[:3,3].tolist()
    pose=search(inputs,source,wrist,reg,patch,shoulder,limits,deadline,hand=cloud,collision=collision,seed=moved)
    if pose is None:return None
    return dict(pose,xyz=(np.asarray(pose["xyz"])-np.asarray(offset)).tolist())

def choose(search,c,reg,source,wrist,patch,shoulder,limits,deadline,cloud,collision,seed,offset,workspace):
    from .coherent import fit as ordinary
    from .view_direction import footprint
    view=workspace.visibility
    if (reg.get("cad")!="cup" or c.get("side")!="right" or view is None or view.error
        or not workspace.frame or workspace.frame!=reg.get("frame_id")
        or not 0.<np.linalg.norm(offset)<=.009):
        return ordinary(search,c,reg,source,wrist,patch,shoulder,limits,deadline,cloud,collision,seed,offset)
    outline=footprint(view,cloud.world(wrist),stride=4)
    if not outline or outline[1]<7.:
        return ordinary(search,c,reg,source,wrist,patch,shoulder,limits,deadline,cloud,collision,seed,offset)
    proposed=start(c,reg,np.asarray(patch["normal_object"]),view.sensor[:3,3],(.035,-.025,.18))
    return fit(search,c,reg,source,wrist,patch,shoulder,limits,deadline,cloud,collision,proposed,offset)
