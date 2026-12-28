"""Pose-only suggestions for a new, measured, unloaded right-hand alignment.

The signed reference orientation is a fitting objective only. Never return
a hand command, an object displacement, or permission to use a prior grasp.
"""
from time import monotonic
import itertools
import numpy as np
from scipy.spatial.transform import Rotation
from .view_direction import footprint


def proposals(ws,base,H,target,measured,entry,closing,limit):
    from .axis_bank import enumerate_moves
    return enumerate_moves(base,H) if monotonic()<limit else []

def options(ws,p,current,key,*,limit_s=.42):
    from rsi_agent_hand.common import frame
    t=monotonic()
    candidate=p.grasps[key]
    binding=candidate["binding"]
    if (key!=candidate.get("id") or candidate.get("side")!="right" or ws.frame!=p.frame or
            binding.get("frame_id")!=ws.frame or binding.get("pose_source")!="current" or
            p.latest.get("stale") is not False or p.latest.get("calibration")!="current"):
        return None
    measured,via,end,base,palm=current
    H,base=np.asarray(palm),np.asarray(base)
    local=base[:3,:3].T@(H[:3,3]-base[:3,3])
    if not (.078<local[0]<.218 and -.162<local[1]<-.063 and .095<local[2]<.252):
        return None
    index=ws.groups["right","hand"]
    goal=np.asarray(binding["world_T_object"])@frame(candidate["squeeze"][-1])
    records=p.records()
    shoulder=np.asarray(records["shoulders"]["right"])
    positions=proposals(ws,base,H,goal,measured[index],via[index],end[index],t+.7*limit_s)
    if -.162<local[1]<-.063:
        from .axis_fit import reorient
        positions=reorient(ws,base,H,goal,measured,via,end,positions,deadline=t+.78*limit_s)
    from .axis_fit import cover
    positions=cover(positions)
    passed=[]
    for item in positions:
        if monotonic()>t+limit_s or len(passed)>=40:break
        step=base[:3,:3]@item["delta"]
        if (H[:3,3]-shoulder+step)@step>-.00002:continue
        turn=np.array(item["rotation_world"])
        angle=float(np.linalg.norm(turn))
        # The task alone decides how many full previews it wishes to request.
        # Screen highly coupled rotations before scoring later waypoints.
        if (not .315<=angle<=.55 or item["image_margin"]<7.
                or abs(float(turn@base[:3,2]))>.46):continue
        clearance=.11
        for f in (.25,.5,.75,1.):
            axes=Rotation.from_rotvec(f*turn)*Rotation.from_matrix(H[:3,:3])
            fit=p.arm_advice("right",dict(xyz=H[:3,3]+f*step,xyzw=axes.as_quat()),records)
            if fit["flags"]:break
            clearance=min(.11-abs(fit["straight_wrist_error_m"]),clearance)
        else:
            if clearance>.001:
                passed.append(dict(item,arm_margin_m=float(clearance)))
    from .lead_rank import score as order_paths
    passed=order_paths(ws,base,H,measured,passed,t+.51)
    from .lead_curve import select
    passed=select(ws,base,H,measured,shoulder,passed,deadline=t+.56)
    return dict(schema="open-axis/1",frame_id=p.frame,candidate=key,side="right",
       command=False,motion_authorized=False,requires_full_preview=True,choices=passed,examined=len(positions),
       intended_xyzw=Rotation.from_matrix(goal[:3,:3]).as_quat().tolist(),computed_ms=1000.*(monotonic()-t))
