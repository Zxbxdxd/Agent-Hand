"""Independent left and right free wrist widths, with original interpolation."""
from __future__ import annotations
from copy import copy
import numpy as np
from rsi_oven2.transit import project,signature,triplet


def widen(reference,original,hands,proof,width,*,wait_s=0.):
    if (not proof.get("initial_same") or proof.get("motion_authorized") is not False or
            original.held or reference.held or original.mode!="walk" or reference.mode!="walk" or
            type(width) is not float or not .19<=width<=.245 or
            triplet(original)!=triplet(reference) or original.n!=reference.n):
        raise ValueError("unsupported free hand width")
    row=proof["waypoint"]
    proposed=list(row)
    proposed[1]=max(row[1],width)
    other,note=project(original,hands,proposed,.02)
    if triplet(original)!=triplet(other) or not note["initial_same"]:
        raise ValueError("non-palm reference changed")
    # Only after the arms have passed the crowded beginning. Both wrist
    # proposals have the same orientation, so the interpolation is translational.
    if (not .0<=wait_s<=1.85 or wait_s and wait_s+1.32>reference.n*.02 or
        not np.array_equal(other.rotations[:,3],reference.rotations[:,3])):
        raise ValueError("invalid width blend")
    alpha=np.clip((np.arange(reference.n+1)*.02-wait_s)/1.32,0.,1.)
    ratio=alpha**3*(10.-15.*alpha+6.*alpha**2)
    changed=copy(reference)
    for key in ("markers","rotations"):
        before=getattr(reference,key)
        data=before.copy()
        data[:,3]=getattr(other,key)[:,3]
        if key=="markers" and wait_s:
            data[:,3]=before[:,3]+ratio[:,None]*(data[:,3]-before[:,3])
            data[-1,3]=other.markers[-1,3]
        if not (np.array_equal(data[0],getattr(original,key)[0]) and
                np.array_equal(data[:,:3],before[:,:3]) and np.array_equal(data[:,4],before[:,4])):
            raise ValueError("different origin or loaded hand")
        setattr(changed,key,data)
    changed.__post_init__()
    if (triplet(changed)!=triplet(original) or changed.transfers!=original.transfers or
            changed.land!=original.land):
        raise ValueError("body or timing drift")
    return changed,dict(proof,free_width_m=width,left_waypoint=proposed,
               width_start_s=wait_s,right_unchanged_by_width=True,full_check_required=True,
               hands_after=signature(changed.markers[:,3:],changed.rotations[:,3:]))
