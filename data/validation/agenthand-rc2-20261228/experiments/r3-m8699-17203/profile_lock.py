"""One-use binding of the actual 50 Hz path parameter and finger commands.

Do not feed a preflight trajectory to a controller. Both checks still solve
from fresh robot measurements. An unresolved time-law change is terminal.
"""
from __future__ import annotations
import numpy as np
from .precheck import sha


def open_plan(driver,stamp,origin):
    approved=getattr(driver,"_approved_profile",None)
    driver._approved_profile=None
    driver._current_profile=None
    q=np.asarray(origin)
    body=driver.indices
    i=driver.k.rq
    base=q[i:i+7]
    if (len(body)!=29 or not np.isfinite(q[body]).all() or not np.isfinite(base).all()
            or abs(np.linalg.norm(base[3:])-1.)>1.e-6):
        raise ValueError("invalid robot seed")
    stamp["planning_input"]=dict(base_xyz_wxyz=base.tolist(),axes_rad=q[body].tolist(),
            root_and_axes_sha256=sha(np.r_[base,q[body]]),scope="robot_kinematic_seed")
    if stamp["operation"]=="recheck":
        if (not approved or approved["request"]!=stamp["request_sha256"] or
              approved["preview_call"]+1!=stamp["call"]):
            raise ValueError("unbound_sampling_law")
        driver._current_profile=approved


def parameterize(driver,index,solver,ik,knots,samples,minimum,indices):
    # Holding periods are added separately by the original planner. A
    # preview's travel sample count is a lower bound for this new solve,
    # never a time cap on the native speed/acceleration/jerk protections.
    previous=getattr(driver,"_current_profile",None)
    if previous:
        if not 0<=index<len(previous["motion"]):raise ValueError("missing time law")
        minimum=max(minimum,previous["motion"][index])
    result=solver(ik,knots,samples,minimum,indices)
    if len(result[2])<minimum+1:raise ValueError("invalid native sampling")
    return result


def details(parts):
    blocks=[]
    for part in parts:
        params=np.asarray(part[0],dtype=float)
        meta=part[-1]
        wait=int(round(meta.get("settle_s",0.)/.02))
        total=len(params)-1
        if (params.ndim!=1 or len(part[5])!=len(params) or not np.isfinite(params).all()
              or total!=meta["sample_count"] or not 2<=total-wait<=1250
              or abs(meta["duration"]-.02*total)>1.e-8 or abs(params[0])>1.e-10 or
              not np.allclose(params[total-wait:],1.,atol=1.e-10,rtol=0.) or np.min(np.diff(params))<0.):
            raise ValueError("unsupported timing stream")
        blocks.append(dict(motion=total-wait,settle=wait,phase_sha256=sha(params),
              fingers_sha256=sha([part[1],part[2]]),selected_sha256=sha(part[4]),
              translation_sha256=sha(part[6])))
    return dict(motion=[x["motion"]for x in blocks],identity=sha(blocks),segments=blocks)


def check_plan(driver,stamp,assessment,parts):
    profile=details(parts)
    public=dict(operation=stamp["operation"],request=stamp["request_sha256"],**profile)
    previous=driver._current_profile
    driver._current_profile=driver._approved_profile=None
    diagnostics=[part[-1].pop("_solver_trace") for part in parts]
    stamp["solver_review"]=diagnostics
    stamp["sampling"]=public
    if stamp["operation"]=="preview":
        if assessment["feasible"] and not assessment["issues"]:
            driver._approved_profile=dict(profile,request=stamp["request_sha256"],preview_call=stamp["call"])
    else:
        matched=previous is not None and previous["identity"]==profile["identity"]
        public.update(matched=matched,expected=previous.get("identity")if previous else None)
        if not matched:
            assessment["feasible"]=False
            assessment["issues"].append("sampling_profile_changed")
