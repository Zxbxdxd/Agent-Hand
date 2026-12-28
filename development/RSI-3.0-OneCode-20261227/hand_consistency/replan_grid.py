"""Knot-count sensitivity and original bound-constrained branch comparison."""
from copy import deepcopy
from time import monotonic
import numpy as np
from .recheck_case import Replay


def run(root,allow,oven):
    case=Replay(root,allow,oven)
    src=case.earlier
    request=src["requested"]
    p=case.planner
    rows=[]
    t=monotonic()
    for seconds,mode in [(request[0]["seconds"],"native"),(request[0]["seconds"],"guarded"),
            *[(s,kind)for s in (1.52,1.44,1.60,1.36,1.68,1.76,1.28,1.84,1.92,2.08)for kind in ("native","guarded")]]:
        if monotonic()-t>159:break
        plans=deepcopy(request)
        plans[0]["seconds"]=seconds
        row=dict(request_s=seconds,mode=mode,checks=[])
        rows.append(row)
        trajectories=[]
        def guarded(parts,state,q0,desk,*,origins=None):
            return p._path(parts,state,q0,desk,origins=origins,guarded=True)
        for state in (case.earlier,case.later):
            info=case.evaluate(state,plans,method=guarded if mode=="guarded" else None)
            result={k:info.get(k)for k in ("feasible","issues","error","clearance_mm","wrist_mm","tilt_margin_deg","matches_reference")}
            if info["branches"]:
                result["timing"]=[(a["guarded"],a["segments"][0]["samples"],a["segments"][0]["minimum"])for a in info["branches"]]
                result["recalculated_s"]=[v["segments"][0]["duration"] for v in info["branches"]]
                if len(case.calls)==1:
                    sample=case.calls[0][2][0]
                    u=np.linspace(0.,1.,len(sample))
                    z=np.linspace(.0,1.,101)
                    trajectories.append(np.stack([np.interp(z,u,r) for r in sample.T]))
            row["checks"].append(result)
        if len(trajectories)==2:
            diff=abs(trajectories[0]-trajectories[1])
            row["comparison_rad"]=dict(maximum=float(diff.max()),terminal=float(diff[:,-1].max()),axis=int(diff.max(1).argmax()))
    return dict(source=case.counts,rows=rows,elapsed_s=monotonic()-t,scope="paired_unloaded_preflight",
                motion_authorized=False,robot_output=False,physics_steps=0)
