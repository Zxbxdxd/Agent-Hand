"""A short alternative wrist path with the same nominal arrival and walking duration.

The original and intermediate curves both start from measured kinematics.
The interpolation operates only on an explicitly empty hand slot, and is
finished before the requested destination. Neither input is modified.
"""
from copy import copy
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from rsi_oven2.transit import triplet,signature,project
from .incline import angle_pose


def join(proposed,original,hands,note,entry,delay_s=1.36,span_s=1.38):
    if (proposed.held or original.held or proposed.mode!="walk" or original.mode!="walk"
         or note.get("motion_authorized") is not False or note.get("initial_same") is not True
         or not 1.2<=delay_s<=1.9 or not 1.2<=span_s<=1.8 or delay_s+span_s>=proposed.n*.02):
        raise ValueError("invalid free-hand interval")
    transit,receipt=project(original,hands,entry,.02)
    early,proof=angle_pose(transit,original,receipt,hands,note["roll_right_rad"],note.get("azimuth_right_rad",0.))
    if not (triplet(early)==triplet(original)==triplet(proposed) and
            original.transfers==early.transfers==proposed.transfers and original.n==early.n==proposed.n):
        raise ValueError("incompatible empty-hand paths")
    s=4
    out=copy(proposed)
    out.markers=proposed.markers.copy()
    out.rotations=proposed.rotations.copy()
    f=np.clip((np.arange(original.n+1)*.02-delay_s)/span_s,0.,1.)
    ratio=f*f*f*(10.+f*(-15.+6.*f))
    first=early.rotations[:,s]
    last=proposed.rotations[:,s]
    delta=Rot.from_matrix(last@first.swapaxes(-1,-2)).as_rotvec()
    if np.max(np.linalg.norm(delta,axis=1))>.85:
        raise ValueError("different free hand attitudes")
    orientation=Rot.from_rotvec(ratio[:,None]*delta).as_matrix()@first
    mount=original.rotations[0,s].T@(original.markers[0,s]-np.asarray(hands["right"]["fk"])[:3,3])
    a=early.markers[:,s]-first@mount
    b=proposed.markers[:,s]-last@mount
    location=a+ratio[:,None]*(b-a)+orientation@mount
    out.markers[:,s]=location
    out.rotations[:,s]=orientation
    # Avoid roundoff on either constant part of the blending curve.
    for alpha,ref in ((0.,early),(1.,proposed)):
        out.markers[f==alpha,s]=ref.markers[f==alpha,s]
        out.rotations[f==alpha,s]=ref.rotations[f==alpha,s]
    out.__post_init__()
    if (not np.array_equal(out.markers[:,:4],proposed.markers[:,:4])
            or not np.array_equal(out.rotations[:,:4],proposed.rotations[:,:4])
            or not np.array_equal(out.markers[-1],proposed.markers[-1])
            or not np.array_equal(out.rotations[-1],proposed.rotations[-1])
            or not np.array_equal(out.markers[0],original.markers[0])
            or not np.array_equal(out.rotations[0],original.rotations[0]) or triplet(out)!=triplet(original)):
        raise ValueError("changed landing or start")
    return out,dict(note,right_ingress=list(entry),ingress_delay_s=delay_s,ingress_blend_s=span_s,
                  arrival_unchanged=True,full_check_required=True,
                  hands_after=signature(out.markers[:,3:],out.rotations[:,3:]))
