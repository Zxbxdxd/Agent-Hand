"""Task-space roll and heading proposals for an unloaded, measured palm.

No changes to a signed candidate, contact, gains or native motion. Each
orientation is re-evaluated against the actual requested SO(3) target.
"""
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation
from .view_direction import footprint


ANGLES=((.48,-.085,.045),(.52,-.085,.045),(.52,-.115,.085),
        (.48,-.105,.005),(.52,-.11,.0),(.49,-.12,.11),(.46,-.065,.080))


def turns(base,palm,goal):
    target=Rotation.from_matrix(goal[:3,:3]@palm[:3,:3].T)
    amount=float(target.magnitude())
    local=base[:3,:3].T@target.as_rotvec()
    if not (.62<amount<1.86 and abs(local[0])>.55):return
    for index,body in enumerate(ANGLES):
        rotation=base[:3,:3]@body
        if not .315<=np.linalg.norm(rotation)<=.55:continue
        progress=amount-(target*Rotation.from_rotvec(rotation).inv()).magnitude()
        if progress<.255:continue
        yield index,np.asarray(rotation),float(progress),amount


def reorient(ws,base,palm,goal,measured,via,end,rows,*,deadline):
    alternatives=list(turns(base,palm,goal))
    if not alternatives or not rows:return []
    view=ws.visibility
    hand=ws.groups["right","hand"]
    initial=palm[:3,3]
    origin=measured[hand]-initial
    finish=footprint(view,end[hand],stride=3)
    ready=footprint(view,via[hand],stride=3)
    if finish is None or ready is None:return []
    choices=[]
    shifts={}
    for row in rows:shifts.setdefault(tuple(row["delta"]),row["delta"])
    for move in list(shifts.values())[:48]:
        step=base[:3,:3]@move
        for slot,rotation,progress,amount in alternatives:
            if monotonic()>deadline:break
            world=origin@Rotation.from_rotvec(rotation).as_matrix().T+initial+step
            mask=footprint(view,world,stride=3)
            if not mask or mask[1]<7.:continue
            section=mask[0]>0
            x=int(np.sum((finish[0]>0)&section))
            y=int(np.sum((ready[0]>0)&section))
            cost=float(2*x+y+max(0,16.-mask[1])+90*(amount-progress)+
                     250.*max(0.,.06-ANGLES[slot][2])+2100.*max(0.,move[2]-.041))
            choices.append(dict(delta=move,rotation_world=rotation.tolist(),scale=progress/amount,goal_gap=amount,
                    predicted_reduction_rad=progress,rotation_option=slot,task_rotation=list(ANGLES[slot]),
                    image_margin=mask[1],contact_overlap=x,entry_overlap=y,cost=cost))
    return sorted(choices,key=lambda v:v["cost"])

REDUCED=[[0.4,0.04,0.04],[0.405,-0.015,0.025],[0.39,0.075,0.07],[0.44,-0.045,0.05],[0.43,0.025,0.085],[0.46,-0.02,0.09],[0.47,0.075,0.12],[0.37,0.04,-0.025],[0.33,0.085,-0.05]]

def cover(motions):
    # Give distinct measured-frame displacement proposals a first look
    # before spending the arm-fitting budget on near-identical rotations.
    groups={}
    for row in motions:groups.setdefault(tuple(row["delta"]),[]).append(row)
    for rows in groups.values():
        aim=[.44,-.10,0.] if rows[0]["task_rotation"][0]>0 else [-.34,-.08,.08]
        rows.sort(key=lambda row:float(np.linalg.norm(np.array(row["task_rotation"])-aim)))
    return [rows[i]for i in range(max((len(v) for v in groups.values()),default=0))
               for rows in groups.values()if i<len(rows)]

STEEP=[[0.39,-0.11,-0.045],[0.435,-0.105,-0.03],[0.415,-0.115,0.005],[0.41,-0.135,-0.08],[0.44,-0.1,0],[0.46,-0.105,0.04],[0.4,-0.085,-0.03],[0.44,-0.115,-0.025],[0.52,-0.11,0]]

BOTH=STEEP[:7]+[[-0.34,-0.08,0.08],[-0.37,-0.035,0.11],[-0.4,-0.12,0.13],[-0.335,-0.02,0.16],[-0.42,-0.1,0.08],[-0.32,-0.06,0.01]]

CENTER=[[0.33,0.09,-0.12],[0.36,0.065,-0.075],[0.34,0.08,-0.06],[0.375,-0.06,-0.104],[0.33,0.025,-0.088],[0.36,0.05,-0.05],[0.35,-0.045,-0.17],[0.42,0.08,-0.04]]+BOTH[7:]

ANGLES=tuple(tuple(s) for s in CENTER)
