"""Unloaded elbow-up access to the registered cup's approach corridor.

Preserve the current opening. Prefer a genuine displacement away from the
contact projection. This is geometry advice only, never a sensor exposure,
movement, target registration or change to the original admission criteria.
"""
from time import monotonic
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation
from .view_direction import footprint,risk


def bank(ws,base,palm,shoulder,initial,via,closing,*,deadline):
    v=ws.visibility
    target=footprint(v,closing,stride=3)
    entry=footprint(v,via,stride=3)
    if not target or not entry:return []
    first=footprint(v,initial,stride=3)
    if not first:return []
    center=palm[:3,3]
    facing=base[:3,:3]
    hand=initial-center
    cur=facing.T@(center-base[:3,3])
    origin=center-shoulder
    def extent(grid):
        a=grid>0
        return int((a&(target[0]>0)).sum()),int((a&(entry[0]>0)).sum())
    old,prior=extent(first[0])
    rows=[]
    # Bank specified in the measured base. All alternatives cross a
    # meaningful height interval or sweep away from the active work area.
    steps=product((-.023,-.035,-.050,-.064,-.074,-.004,.009),
                  (-.078,-.059,-.043,-.029,-.016,0.,.018,.036,.058),
                  (.041,.054,.065,.078,.087,.096))
    for d in steps:
        t=facing@d
        if (not .084<np.linalg.norm(t)<=.111 or (origin+t)@t>-.00005):continue
        nominal=cur+d
        if not (.06<nominal[0]<.22 and -.205<nominal[1]<-.051 and .17<nominal[2]<.276):continue
        for variant in ((.0,-.095,.055),(.0,-.065,-.025),(.0,-.16,.088),(.09,-.09,.066),(-.08,-.11,.045),
                        (.0,.0,.0),(.1,.045,.08),(.0,.06,-.075)):
            if monotonic()>deadline:break
            w=facing@variant
            change=Rotation.from_rotvec(w).as_matrix()
            xyz=hand@change.T+t+center
            projected=footprint(v,xyz,stride=3)
            if not projected or projected[1]<7.:continue
            x,y=extent(projected[0])
            view=v.sensor[:3,3]-center-t
            aim=float(-view@change@palm[:3,0]/np.linalg.norm(view))
            if aim<.75:continue
            cost=3.*x+y+65.*(1.-aim)+min(20.,np.linalg.norm(w)*65.)
            rows.append(dict(delta=list(d),rotation_world=w.tolist(),turn_body=list(variant),angle_to_eye=aim,
                       image_margin=projected[1],cost=float(cost),contact_overlap=x,entry_overlap=y,
                       previous_contact=old,previous_entry=prior,approval=False))
    return sorted(rows,key=lambda r:r["cost"])

def advise(ws,p,current,candidate,deadline_s=.43):
    from .lead_rank import score
    t=monotonic()
    measured,entry,terminal,base,palm=current
    base,palm=np.asarray(base),np.asarray(palm)
    position=base[:3,:3].T@(palm[:3,3]-base[:3,3])
    if (not .078<position[0]<.218 or not -.162<position[1]<-.055
            or not .095<position[2]<.242 or -base[:3,2]@palm[:3,0]<.75 or
            p.frame!=ws.frame or p.latest["stale"] is not False or
            p.latest["calibration"]!="current" or not candidate):return None
    state=p.records()
    side="right"
    shoulder=np.asarray(state["shoulders"][side])
    idx=ws.groups[side,"hand"]
    rows=bank(ws,base,palm,shoulder,measured[idx],entry[idx],terminal[idx],deadline=t+deadline_s*.67)
    grouped=[]
    for item in rows:
        if len(grouped)>=30 or monotonic()>t+deadline_s*.87:break
        if (item["contact_overlap"]>=item["previous_contact"] or
            item["entry_overlap"]>=item["previous_entry"] or item["image_margin"]<7):continue
        step=base[:3,:3]@item["delta"]
        margin=.11
        for f in (.25,.5,.75,1.):
            axes=Rotation.from_rotvec(np.asarray(item["rotation_world"])*f)*Rotation.from_matrix(palm[:3,:3])
            result=p.arm_advice(side,dict(xyz=palm[:3,3]+f*step,xyzw=axes.as_quat()),state)
            if result["flags"]:break
            margin=min(margin,.11-abs(result["straight_wrist_error_m"]))
        else:
            if margin>.001:grouped.append(dict(item,arm_margin_m=margin))
    ordered=score(ws,base,palm,measured,grouped,t+deadline_s)
    options=[s for s in ordered if s["early_depth"]["sampled_inside"]==0][:3]
    return dict(schema="free-height/1",frame_id=ws.frame,candidate=candidate,ref=position.tolist(),
       side="right",choices=options,permitted=False,observed_improvement=False,checked_after_motion=False,
       status="proposed" if options else "unresolved",elapsed_ms=1000.*(monotonic()-t))
