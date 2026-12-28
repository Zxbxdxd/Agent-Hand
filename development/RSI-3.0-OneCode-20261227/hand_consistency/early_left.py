"""Use an independently declared left-hand entry on an unloaded walk.

The timing of feet and chest, arm command ownership, right hand, initial
markers and the complete two-arm preflight are unchanged.
"""
from copy import copy
import numpy as np
from rsi_oven2.transit import project,signature,triplet
from .free_palm import widen


def separate(ref,original,hands,proof,entry,width,wait):
    if original.held or ref.held or not proof.get("initial_same") or proof.get("motion_authorized") is not False:
        raise ValueError("not a freely movable pair")
    early,meta=project(original,hands,entry,.02)
    outgoing,note=widen(early,original,hands,meta,width,wait_s=wait)
    revised=copy(ref)
    for key in ("markers","rotations"):
        before=getattr(ref,key)
        after=before.copy()
        after[:,3]=getattr(outgoing,key)[:,3]
        if (not np.array_equal(after[0],getattr(original,key)[0])
              or not np.array_equal(after[:,:3],before[:,:3]) or not np.array_equal(before[:,4],after[:,4])):
            raise ValueError("incorrect independent free-hand proposal")
        setattr(revised,key,after)
    revised.__post_init__()
    if (triplet(original)!=triplet(revised) or revised.land!=original.land or
            (revised.n,revised.transfers)!=(original.n,original.transfers)):
        raise ValueError("incoming reference mismatch")
    return revised,dict(proof,separate_left=list(entry),free_width_m=width,width_start_s=wait,
             left_waypoint=note["left_waypoint"],right_unchanged_by_width=True,full_check_required=True,
             hands_after=signature(revised.markers[:,3:],revised.rotations[:,3:]))
