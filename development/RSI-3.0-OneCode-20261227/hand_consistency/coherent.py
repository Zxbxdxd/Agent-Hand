"""Find an open-hand reference for the complete requested offset and grip.

The sealed candidate is never edited. Work only on reference poses needed
for the free segment. The original solver checks the complete stroke again.
"""
import numpy as np


def input_points(raw,reg,offset):
    if not (np.linalg.norm(offset)<=.009 and np.isfinite(offset).all()):raise ValueError("offset bound")
    # These are unapproved mathematical inputs without a candidate ID.
    out={}
    delta=np.asarray(reg["world_T_object"])[:3,:3].T@offset
    for k in ("pregrasp","squeeze"):
        p=raw[k][-1]
        out[k]=[dict(p,position_in_object_m=(np.asarray(p["position_in_object_m"])+delta).tolist())]
    return out


def fit(geometry,raw,reg,source,now,patch,shoulder,limits,deadline,hand,collision,seed,wrist):
    delta=np.asarray(wrist,float)
    moved=seed.copy()
    moved[:3,3]+=np.asarray(reg["world_T_object"])[:3,:3].T@delta
    bounds=input_points(raw,reg,delta)
    value=geometry(bounds,source,now,reg,patch,shoulder,limits,deadline,hand=hand,collision=collision,seed=moved)
    if value is None:return None
    # OneCode explicitly adds the common translation to the approved command.
    # Return the unshifted display pose so this displacement is applied once.
    return dict(value,xyz=(np.asarray(value["xyz"])-delta).tolist())
