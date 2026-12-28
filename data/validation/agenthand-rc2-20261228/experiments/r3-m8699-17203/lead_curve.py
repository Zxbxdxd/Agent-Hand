"""Score independent, continuous free-hand bends before any contact request.

Every candidate consists only of two unloaded translations and rotations.
The original proposal endpoint and total duration are preserved. Both
segments and the joining point must be submitted as one original preview.
"""
from time import monotonic
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation
from .view_direction import risk


def choices(ws,base,palm,initial,shoulder,proposal,*,deadline,cap=8):
    if not proposal:return []
    pivot=palm[:3,3]
    current=pivot-shoulder
    offsets=initial[ws.groups["right","hand"]]-pivot
    grid=np.linspace(0.,1.,16)
    turns={}
    best=[]
    for entry in proposal[:cap]:
        displacement=base[:3,:3]@entry["delta"]
        omega=np.asarray(entry["rotation_world"])
        end=current+displacement
        if np.linalg.norm(end)>.98*np.linalg.norm(current):continue
        for vec in ((0,0,0),(-24,0,-6),(-35,-17,0),(-20,18,-6),(-22,25,0),
                    (0,28,-7),(0,-25,-7),(-32,-10,-17),(12,24,4),
                    (-13,-24,-14),(-8,28,14),(8,29,1),(-24,23,-14)):
            first=.47*displacement+base[:3,:3]@np.asarray(vec)*.001
            second=displacement-first
            if ((current+first)@first>-.00001 or end@second>-.00001 or
                np.linalg.norm(first)>.075 or np.linalg.norm(second)>.083):
                continue
            for portion in (.31,.50,.68):
                if monotonic()>=deadline:break
                line=np.vstack([grid[:,None]*first,first+grid[1:,None]*second])
                fraction=np.r_[portion*grid,portion+(1.-portion)*grid[1:]]
                key=(tuple(omega),portion)
                if key not in turns:turns[key]=Rotation.from_rotvec(fraction[:,None]*omega).as_matrix()
                rotation=turns[key]
                hull=np.einsum("ijk,abk->iabj",rotation,offsets)+(pivot+line)[:,None,None,:]
                deep,near=risk(ws,hull[1:])
                score=entry["cost"]+6.*near+np.linalg.norm(vec)*.7+30.*abs(portion-.5)
                best.append(dict(original=entry,first_delta=(base[:3,:3].T@first).tolist(),
                              fraction=portion,relative_mm=list(vec),inside=deep,near=near,
                              score=float(score),motion_authorized=False))
        if monotonic()>=deadline:break
    return sorted(best,key=lambda z:(z["inside"]>0,z["inside"],z["near"]>0,z["score"]))


def plan(base,row):
    start=base[:3,:3]@row["first_delta"]
    stop=base[:3,:3]@row["original"]["delta"]
    angle=np.asarray(row["original"]["rotation_world"])
    fraction=row["fraction"]
    return [dict(seconds=.70,right=dict(use_measured=True,express="world",
                 delta_m=start.tolist(),rotvec=(fraction*angle).tolist())),
            dict(seconds=.76,settle_s=.4,right=dict(express="world",
                 delta_m=(stop-start).tolist(),rotvec=((1.-fraction)*angle).tolist()))]


def select(ws,base,palm,initial,shoulder,passed,*,deadline):
    """Keep the best direct route when no sampled intrusion is observed.

    A detour may replace a suspect route only in the advisory queue. Never
    promote a route to feasible and never bypass a real full-body check.
    """
    if not passed:return []
    origin=palm[:3,3]
    cloud=initial[ws.groups["right","hand"]]-origin
    direct=[]
    u=np.linspace(0.,1.,31)[1:]
    for i,option in enumerate(passed):
        if monotonic()>=deadline:break
        step=base[:3,:3]@option["delta"]
        turn=np.asarray(option["rotation_world"])
        rotation=Rotation.from_rotvec(u[:,None]*turn).as_matrix()
        moved=np.einsum("ijk,abk->iabj",rotation,cloud)+(origin+u[:,None]*step)[:,None,None,:]
        deep,near=risk(ws,moved)
        direct.append(dict(option,inside=deep,near=near,
                     score=option["cost"]+near*6.,via=None,advice_only=True))
    if not direct:return []
    bends=[]
    if all(x["inside"] or x["near"] for x in direct):
        for record in choices(ws,base,palm,initial,shoulder,passed,deadline=deadline):
            if not any(record["relative_mm"]):continue
            via={k:record[k] for k in ("relative_mm","first_delta","fraction","motion_authorized")}
            bends.append(dict(record["original"],inside=record["inside"],near=record["near"],
                         score=record["score"],via=via,advice_only=True))
    ranked=sorted(direct+bends,key=lambda p:(p["inside"]>0,p["inside"],p["near"]>0,p["score"]))
    output=[]
    for candidate in ranked:
        def ref(a):
            return np.asarray(a["via"]["first_delta"]) if a["via"] else .47*np.asarray(a["delta"])
        if any(np.linalg.norm(ref(c)-ref(candidate))<.012 and
                  np.linalg.norm(np.subtract(c["delta"],candidate["delta"]))<.016 for c in output):
            continue
        output.append(candidate)
        if len(output)==5:break
    if bends and direct and len(output)>1:
        straight=direct[0]
        if not any(v['via'] is None for v in output[:2]):
            output=[output[0],straight]+[v for v in output[1:] if v is not straight]
    return output[:5]
