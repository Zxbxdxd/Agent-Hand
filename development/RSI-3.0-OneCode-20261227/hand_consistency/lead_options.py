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
    view=ws.visibility
    shift=base[:3,:3]
    origin=H[:3,3]
    axis=Rotation.from_matrix(target[:3,:3]@H[:3,:3].T).as_rotvec()
    amount=float(np.linalg.norm(axis))
    if not .55<amount<2.1:return []
    finish=footprint(view,closing,stride=3)
    ready=footprint(view,entry,stride=3)
    if finish is None or ready is None:return []
    local=shift.T@(origin-base[:3,3])
    current=measured-origin
    rows=[]
    options=list(itertools.product((-.007,-.027,-.037,-.042,-.056,-.075,.009,.021),(-.072,-.055,-.035,-.014,.0,.018,.039,.055,.069,.085),
                                    (.034,.052,.063,.069,.075,.086,.092)))
    for forward,lateral,rise in options:
        step=np.array([forward,lateral,rise])
        if not .084<np.linalg.norm(step)<.113:continue
        pos=local+step
        if not (.062<=pos[0]<=.238 and -.208<pos[1]<-.056 and .095<pos[2]<.269):continue
        for scale in (.28,.33,.40):
            if monotonic()>limit:break
            movement=shift@step
            rot=axis*scale
            if not .315<=np.linalg.norm(rot)<=.55:continue
            ray=Rotation.from_rotvec(rot).as_matrix()
            prediction=current@ray.T+origin+movement
            mask=footprint(view,prediction,stride=3)
            if not mask or mask[1]<6.:continue
            where=mask[0]>0
            x=int(np.sum((finish[0]>0)&where))
            y=int(np.sum((ready[0]>0)&where))
            cost=2*x+y+np.maximum(0.,19.-mask[1])+90.*(1.-scale)*amount
            rows.append(dict(delta=step.tolist(),rotation_world=rot.tolist(),scale=scale,goal_gap=amount,
                          axis=axis.tolist(),image_margin=mask[1],contact_overlap=x,entry_overlap=y,
                          cost=float(cost)))
    return sorted(rows,key=lambda r:r["cost"])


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
    passed=[]
    for item in positions:
        if monotonic()>t+limit_s or len(passed)>=5:break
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
    return dict(schema="open-axis/1",frame_id=p.frame,candidate=key,side="right",
       command=False,motion_authorized=False,requires_full_preview=True,choices=passed,examined=len(positions),
       intended_xyzw=Rotation.from_matrix(goal[:3,:3]).as_quat().tolist(),computed_ms=1000.*(monotonic()-t))
