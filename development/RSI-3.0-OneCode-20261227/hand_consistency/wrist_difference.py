"""Measure planning drift only when every wrist digest matches the sealed source."""
from time import monotonic
from scipy.spatial.transform import Rotation
import numpy as np
from .precheck import sha


def difference(a,b):
    x,y=np.array(a),np.array(b)
    if (x.shape!=y.shape or x.ndim!=3 or x.shape[1:]!=(4,4) or not len(x)
       or not np.isfinite(x).all() or not np.isfinite(y).all()):raise ValueError("unmatched pose sequence")
    for q in (x,y):
        r=q[:,:3,:3]
        if (not np.allclose(np.linalg.det(r),1.,atol=1e-6,rtol=0.) or
            not np.allclose(r.swapaxes(1,2)@r,np.eye(3),atol=1e-6,rtol=0.) or
            not np.allclose(q[:,3,:],[0,0,0,1],atol=1e-8,rtol=0.)):raise ValueError("invalid transform")
    mm=np.linalg.norm(x[:,:3,3]-y[:,:3,3],axis=1)*1000
    deg=np.degrees(Rotation.from_matrix(x[:,:3,:3]@y[:,:3,:3].swapaxes(1,2)).magnitude())
    return dict(samples=len(x),max_mm=float(mm.max()),max_deg=float(deg.max()),
        final_mm=float(mm[-1]),final_deg=float(deg[-1]),max_index_mm=int(mm.argmax()),
        max_index_deg=int(deg.argmax()))


def measure(trial,values,out,t):
    a,b=trial.earlier,trial.later
    same=bool(a["sampling"]and b["sampling"]and a["sampling"]["identity"]==
                  b["sampling"]["identity"]==b["sampling"]["expected"] and b["sampling"]["matched"])
    result=dict(frame=trial.counts,preview=a["call"],recheck=b["call"],same_timing=same,
           matched=[x["comparison"]["matches_reference"] for x in out],
           scope="paired original planned wrist reference only",motion_authorized=False,robot_output=False,
           physics_steps=0,elapsed_s=monotonic()-t,preflight=[s["feasible"]for s in [a,b]],reconstructed=False)
    if not (same and all(result["matched"]) and all(x is not None for x in values)):return result
    for sealed,raw in zip((a,b),values):
        if not all(sha(rows)==rec["trajectory"] for rows,rec in zip(raw,sealed["body_samples"],strict=True)):
            raise ValueError("reference changed")
    rows=[]
    for j,(p,q) in enumerate(zip(*values,strict=True),1):
        detail={s:difference([v[s] for v in p],[v[s] for v in q]) for s in ("left","right")}
        rows.append(dict(segment=j,preview_sha=sha(p),recheck_sha=sha(q),**detail))
    return dict(result,segments=rows,reconstructed=True,elapsed_s=monotonic()-t)
