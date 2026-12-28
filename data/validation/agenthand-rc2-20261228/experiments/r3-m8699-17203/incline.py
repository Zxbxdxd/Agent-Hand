"""Empty-palm orientation proposal for a single explicitly selected transit.

Keep the physical palm centre, starting pose, original timing and the four
other native marker slots unchanged. Only the right wrist rolls to present
either surface of the hand to the head camera. All physical preview gates remain downstream.
"""
from __future__ import annotations
from copy import copy
import numpy as np
from scipy.spatial.transform import Rotation

from rsi_oven2.transit import signature,triplet


def angle_pose(reference,original,proof,hands,inclination,azimuth=0.):
    if (not -.71<=azimuth<=.36 or not -1.50<=inclination<=.84 or inclination==0. or reference.mode!="walk" or original.held or reference.held or
            proof.get("motion_authorized") is not False or proof.get("initial_same") is not True or
            reference.n!=original.n or triplet(original)!=triplet(reference)):
        raise ValueError("invalid empty-hand hypothesis")
    s=4
    palm=np.asarray(hands["right"]["fk"])
    attachment=palm[:3,:3].T@original.rotations[0,s]
    offset=palm[:3,:3].T@(original.markers[0,s]-palm[:3,3])
    yaw=Rotation.from_rotvec(np.outer(reference.yaw,[0.,0.,1.])).as_matrix()
    if not .04<np.linalg.norm(offset)<.12:raise ValueError("incorrect marker arm")
    duration=proof["waypoint"][4]
    alpha=np.clip(np.arange(reference.n+1)*.02/duration,0.,1.)
    u=alpha**3*(10.-15.*alpha+6.*alpha**2)
    prev=reference.rotations[:,s]@attachment.T
    local=yaw[0].T@palm[:3,:3]
    desired=yaw[-1].T@prev[-1]@Rotation.from_rotvec([0.,0.,inclination]).as_matrix()
    desired=Rotation.from_rotvec([0.,0.,azimuth]).as_matrix()@desired
    change=Rotation.from_matrix(desired@local.T).as_rotvec()
    if np.linalg.norm(change)>1.42:raise ValueError("excessive initial palm motion")
    rotation=yaw@Rotation.from_rotvec(u[:,None]*change).as_matrix()@local
    center=reference.markers[:,s]-prev@offset
    revised=copy(reference)
    revised.markers=reference.markers.copy()
    revised.rotations=reference.rotations.copy()
    revised.rotations[:,s]=rotation@attachment
    revised.markers[:,s]=center+rotation@offset
    if (not np.allclose(revised.markers[0],original.markers[0],atol=1.e-9,rtol=0.) or
            not np.allclose(revised.rotations[0],original.rotations[0],atol=1.e-9,rtol=0.)):
        raise ValueError("incorrect start pose")
    revised.markers[0]=original.markers[0]
    revised.rotations[0]=original.rotations[0]
    revised.__post_init__()
    error=float(np.max(abs(revised.markers[:,s]-revised.rotations[:,s]@attachment.T@offset-center)))
    if (not np.array_equal(reference.markers[:,:s],revised.markers[:,:s])
          or not np.array_equal(reference.rotations[:,:s],revised.rotations[:,:s])
          or error>1.e-8 or triplet(revised)!=triplet(original) or
          revised.land!=original.land or revised.transfers!=original.transfers):
        raise ValueError("incompatible marker proposal")
    info=dict(proof,roll_right_rad=inclination,azimuth_right_rad=azimuth,initial_change_rad=float(np.linalg.norm(change)),
              fixed_center_error_m=error,hands_after=signature(revised.markers[:,3:],revised.rotations[:,3:]),
              left_unchanged=True,full_check_required=True)
    return revised,info
