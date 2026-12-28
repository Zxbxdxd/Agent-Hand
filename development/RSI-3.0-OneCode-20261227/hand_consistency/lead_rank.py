"""Screen early depth conflicts among unsubmitted, unloaded alignments.

Only advisory costs. Every returned proposal is still subject to the
original two-arm continuous preflight and physical recheck.
"""
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation
from .view_direction import risk


def score(ws,base,palm,initial,choices,deadline):
    if not choices:return []
    pivot=palm[:3,3]
    hand=initial[ws.groups["right","hand"]]-pivot
    forearm=initial[ws.groups["right","forearm"]]-pivot
    probe=np.linspace(0.,1.,25)[1:]
    # Add more intermediate points around the onset of the roll.
    u=np.sort(np.r_[probe,.012,.022,.031,.06,.105,.145])
    graded=[]
    for i,value in enumerate(choices):
        if monotonic()>deadline:break
        translation=base[:3,:3]@value["delta"]
        omega=np.asarray(value["rotation_world"])
        r=Rotation.from_rotvec(u[:,None]*omega).as_matrix()
        path=pivot+u[:,None]*translation
        def curve(part):return np.einsum("ijk,abk->iabj",r,part)+path[:,None,None,:]
        deep,near=risk(ws,curve(hand))
        arm,buffer=risk(ws,curve(forearm))
        loss=value["cost"]+24.*near+4.*buffer+120.*np.linalg.norm(omega)+60.*max(0.,.025-(value["arm_margin_m"] if "arm_margin_m" in value else value["arm_reserve_m"]))/.025
        extra=dict(sampled_inside=deep,sampled_3mm=near,arm_risk=arm,arm_near=buffer,
                    index=i,soft_cost=float(loss),samples=len(u),approval=False)
        graded.append(dict(value,early_depth=extra))
    ordered=sorted(graded,key=lambda x: (x["early_depth"]["sampled_inside"]>0,
              x["early_depth"]["sampled_inside"],x["early_depth"]["arm_risk"],x["early_depth"]["soft_cost"]))
    # Distinct trajectories before tiny variants of one blocked path.
    chosen=[]
    deferred=[]
    for x in ordered:
        if any(np.linalg.norm(np.subtract(x["delta"],other["delta"]))<.014 for other in chosen):
            deferred.append(x)
        else:chosen.append(x)
    return chosen+deferred
