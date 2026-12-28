"""A bounded wrist hypothesis from the registered support plane, not a new object pose."""
import numpy as np


def proposal(reg,patch,eye,*,limit=.010,reserve_fraction=0.):
    f=reg.get("frame_id")
    if (not f or reg.get("observation_id")!=f or reg.get("source")!="sam3_wapr_rgbd"
            or reg.get("calibration")!="current" or reg.get("pose_source")!="current"
            or not patch or patch.get("id")!="visible_surface_"+f or
            patch.get("method")!="visible_rgbd_band" or patch.get("points",0)<24
            or not 0.<=patch.get("p90_m",1.)<=.003):
        return None
    T=np.asarray(reg["world_T_object"],float)
    n=np.asarray(patch["normal_object"],float)
    bound=np.asarray(reg["profile"]["bounds"],float)
    region=np.asarray(patch["bounds_object_m"],float)
    if (T.shape!=(4,4) or bound.shape!=(2,3) or region.shape!=(2,3) or n.shape!=(3,) or
            not np.isfinite(bound+region).all() or not np.isfinite(T).all() or
            not abs(np.linalg.norm(n)-1.)<=.001 or n[2]<.993 or
            not (T[:3,:3]@n)[2]>.993 or not .001<limit<=.012):return None
    foot=np.r_[bound[:,:2].mean(axis=0),bound[0,2]]
    if np.any(foot<region[0]) or np.any(foot>region[1]):return None
    # Only translate the planned wrist. The direction is the calibrated ray
    # through the registered centre. The current observation remains immutable.
    v=T[:3,:3].T@(np.asarray(eye)-T[:3,3])
    norm=np.linalg.norm(v)
    if not .15<norm<2.0:return None
    v=v/norm
    if not v@n>.38:return None
    residual=float(patch["offset_m"]-n@foot)
    step=residual/float(v@n)
    if not (0.<residual<=.009 and step<=limit and residual>patch["p90_m"]):return None
    if not 0.<=reserve_fraction<=1.:raise ValueError("invalid fixed support spread fraction")
    # Reserve only a fraction of the reported within-patch depth spread
    # in the free wrist reference, never more than the declared tolerance.
    extra=float(min(.001,patch["p90_m"]*reserve_fraction,(limit-step)*float(v@n)))
    step+=extra/float(v@n)
    d=step*v
    if np.any(foot+d<region[0]) or np.any(foot+d>region[1]):return None
    return dict(frame_id=f,observation_id=f,instance_id=reg["instance_id"],object_id=reg["object_id"],
         delta_m=(T[:3,:3]@d).tolist(),offset_m=step,residual_m=residual,reference="support_clearance",
         spread_reserve_m=extra,spread_fraction=reserve_fraction,support_p90_m=float(patch["p90_m"]),
         motion_authorized=False,pose_changed=False,original_preview_required=True)

def registered_options(host,request,offers,reg,patch,workspace,*,reserve_fraction=0.,source=None,hand=None):
    """Keep the CAD/candidate fixed; propose a separate, explicit task-space plan."""
    import hashlib,json
    touches=request.get("required",[])
    if (request.get("role")!="lift" or not touches or not reg or not reg.get("frame_id") or
        reg.get("frame_id")!=workspace.frame or workspace.visibility is None):
        return []
    # Only declared opposing pads with explicit contact tolerances admit a hint.
    if not all(d.get("surface")=="pad" and "point_object_m" in d and
               "tolerance_m" in d for d in touches):return []
    if "thumb" not in {d["digit"] for d in touches} or not any(d["digit"] in
            ("index","middle","ring","pinky") for d in touches):return []
    limit=min(.009,min(float(t["tolerance_m"])for t in touches))
    value=proposal(reg,patch,workspace.visibility.sensor[:3,3],limit=limit,reserve_fraction=reserve_fraction)
    if not value:return []
    options=[]
    for offer in offers:
        if not offer.get("feasible") or offer.get("side")!="right":continue
        cid=offer["id"]
        parent=host.get(cid)
        if (not parent or parent.get("side")!="right" or
                parent["binding"].get("frame_id")!=reg["frame_id"] or
                parent["binding"].get("world_T_object")!=reg["world_T_object"]):
            continue
        from .tangent import refine
        candidate_value=refine(workspace,reg,parent,hand,source,patch,value,limit,guard=0.)
        plan=dict(candidate_value,candidate=cid,side="right",schema="agent-hand-wrist-proposal/1",
                  bound_m=limit,contact_axes_preserved=True,unverified=True,
                  start="pregrasp",end="squeeze",basis="support_ray_and_tangent" if candidate_value["tangent"] else "observed_support_and_registered_optical_ray")
        key=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        options.append(dict(plan,reference_id=key))
    return options
