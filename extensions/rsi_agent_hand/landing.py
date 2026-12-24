"""Bounded XY correction from a fresh external pose before a vertical descent.

No object, shape, side, target position or simulator state is embedded here.
"""
import numpy as np
from .common import require,scalar


def in_air(samples, target, now_s, *, limit_m, speed_bound_m_s=.048):
    """Five recent full-rate poses. Decline cross-frame or moving references."""
    limit=scalar(limit_m,"limit_m",0.,.015)
    speed=scalar(speed_bound_m_s,"speed_bound_m_s",.001,.25)
    goal=np.asarray(target,dtype=float)
    require(goal.shape==(2,) and np.isfinite(goal).all(),"invalid_landing_target")
    require(len(samples)==5 and all(type(r) is dict for r in samples),"need_five_frames","stale_observation")
    key=samples[-1].get("instance")
    require(isinstance(key,str) and key and all(s.get("instance")==key and s.get("frame")=="world"
            and s.get("source") in ("sim_marker","rgbd","external_marker")
            and s["source"]==samples[-1]["source"] for s in samples),"inconsistent_markers","stale_observation")
    t=np.asarray([s.get("time_s") for s in samples],float)
    p=np.asarray([s.get("xy_m") for s in samples],float)
    require(t.shape==(5,) and p.shape==(5,2) and np.isfinite(t).all() and np.isfinite(p).all()
          and np.all(np.diff(t)>0) and np.diff(t).max()<=.08001 and 0.<=now_s-t[-1]<=.08001,
          "invalid_landing_sample","stale_observation")
    v=np.linalg.norm(p[-1]-p[0])/(t[-1]-t[0])
    require(v<=speed and np.max(np.ptp(p,axis=0))<=.003,"marker_in_motion","stale_observation")
    raw=goal-np.median(p,axis=0)
    correction=raw*min(1.,limit/max(1.e-12,np.linalg.norm(raw)))
    return correction,dict(requested_m=raw.tolist(),delta_m=correction.tolist(),
                    max_m=limit,estimated_speed_m_s=float(v),source=samples[-1]["source"],
                    observed_through_s=float(t[-1]),measured_release=None)
