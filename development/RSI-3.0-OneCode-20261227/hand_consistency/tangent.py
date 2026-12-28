"""Finite, current-frame offsets for a pregrasp and squeeze pair.

Use a calibrated optical endpoint strictly as a ranking cue. All fingers
follow the signed proposal. No change to WAPR, support, or any final decision.
"""
from time import monotonic
from scipy.spatial import QhullError
import numpy as np
from .geometry_projection import vertices,intersect
from .clear_space import in_sensor


def choices(initial,normal,sigma,limit):
    initial=np.asarray(initial,float)
    normal=np.asarray(normal,float)
    if (initial.shape!=(3,) or normal.shape!=(3,) or not 0.<sigma<=.003 or not 0.<limit<=.009
       or not np.isfinite(initial+normal).all() or abs(np.linalg.norm(normal)-1.)>.001
       or normal[2]<.993 or np.linalg.norm(initial)>limit):return
    normal=normal/np.linalg.norm(normal)
    side=np.cross(normal,initial)
    if np.linalg.norm(side)<.001:return
    side/=np.linalg.norm(side)
    flat=np.cross(side,normal)
    for a,b in ((0.,0.),(-.5,.0),(.5,.0),(.0,.5),(-.5,.5),(.5,.5),(-.5,-.5),(.5,-.5)):
        delta=(a*side+b*flat)*min(sigma,.001)
        offset=initial+delta
        if np.linalg.norm(offset)<=limit and abs(float(delta@normal))<1.e-10:
            yield (a,b),delta,offset


def points(ws,c,hand,source,reg):
    from rsi_agent_hand.common import frame
    last=c["squeeze"][-1]
    pose=np.asarray(reg["world_T_object"])@frame(last)
    cloud=hand.points(source.profile.vector(last["joints_rad"]))
    xyz=cloud@pose[:3,:3].T+pose[:3,3]
    if len(xyz)!=len(ws.groups["right","hand"]):raise ValueError("hand CAD mismatch")
    return [vertices(ws,"right",j,b)[1] for j,b in enumerate(xyz)]


def count(v,shells,delta,reserve,deadline):
    blocked=0
    for body in shells:
        if monotonic()>deadline:return None
        pts=body+delta
        if not in_sensor(pts,v.rgb,v.K,v.shape,v.near,reserve):return None
        if not in_sensor(pts,v.sensor,v.k,v.depth.shape,v.near,reserve):return None
        result=intersect(v,pts,bound=reserve)
        if result is None:return None
        blocked+=len(result[0])
    return int(blocked)


def refine(ws,reg,c,hand,source,patch,prior,limit,*,allowed=.28,guard=.00005):
    v=ws.visibility
    begin=monotonic()
    unchanged=dict(prior,tangent=None)
    if (v is None or v.error or not ws.frame or ws.frame!=reg["frame_id"] or
          ws.frame!=prior["frame_id"] or prior["motion_authorized"] is not False or
          reg.get("pose_source")!="current" or reg.get("source")!="sam3_wapr_rgbd" or
          reg.get("calibration")!="current" or not 0.<allowed<=2.):return unchanged
    try:
        T=np.asarray(reg["world_T_object"])
        direction=T[:3,:3]@np.asarray(patch["normal_object"])
        bounds=np.asarray(reg["profile"]["bounds"])
        foot=np.r_[bounds[:,:2].mean(axis=0),bounds[0,2]]
        region=np.asarray(patch["bounds_object_m"])
        if region.shape!=(2,3) or not np.isfinite(region).all():return unchanged
        hulls=points(ws,c,hand,source,reg)
        nominal=None
        rows=[]
        for basis,delta,extra in choices(prior["delta_m"],direction,patch["p90_m"],limit):
            local=foot+T[:3,:3].T@extra
            if not (np.all(local>=region[0]) and np.all(local<=region[1])):continue
            number=count(v,hulls,extra,guard,begin+allowed)
            if number is None:return unchanged
            rows.append([*basis,number])
            if nominal is None:nominal=number
            if nominal==0:return unchanged
            if number==0:
                return dict(prior,offset_m=float(np.linalg.norm(extra)),delta_m=extra.tolist(),
                     tangent=dict(schema="support-tangent/1",nominal_m=prior["delta_m"],new_m=extra.tolist(),
                           relative_m=delta.tolist(),basis=list(basis),normal=direction.tolist(),
                           clearance_m=guard,compared=rows,measured_p90_m=patch["p90_m"],active_contacts_changed=False,
                           motion_authorized=False,preview_required=True,forecast="nominal_endpoint_only",
                           elapsed_ms=1000.*(monotonic()-begin)))
    except (QhullError,IndexError,ValueError,ArithmeticError,np.linalg.LinAlgError):
        return unchanged
    return unchanged
