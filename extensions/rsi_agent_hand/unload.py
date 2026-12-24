"""Bounded approach to an explicitly requested release posture.

Only opposition headroom and idle-finger clearance may change. The caller
owns the trajectory duration and the separate measured support check.
"""
import numpy as np

from .common import require,scalar


def release_shape(hand,contacts,reference,*,opposition_reserve_rad=0.,idle_ring_rad=0.):
    reserve=scalar(opposition_reserve_rad,"opposition_reserve_rad",0.,.060)
    ring=scalar(idle_ring_rad,"idle_ring_rad",0.,.22)
    active={c["digit"] for c in contacts}
    q=np.asarray(reference,float)
    p=hand.profile
    require(q.shape==(6,) and np.isfinite(q).all() and
            ((q>=p.lower)&(q<=p.upper)).all(),"release_reference")
    command=q.copy()
    require(p.active[0].endswith("_thumb_metacarpal_joint") and
            p.active[4].endswith("_ring_proximal_joint"),"unexpected_actuator_order","source_mismatch")
    if reserve:
        limit=hand.opposition_limit()
        require(q[0]<=limit+1.e-8,"invalid_opposition_reference","source_mismatch")
        command[0]=min(q[0],limit-reserve)
    if ring:
        require("ring" not in active,"ring_not_idle","invalid_request")
        command[4]+=ring
    require(((command>=p.lower)&(command<=p.upper)).all(),"release_limit","no_solution")
    return command,dict(requested_rad=q.tolist(),command_rad=command.tolist(),
            active=sorted(active),correction_rad=(command-q).tolist(),
            pressure_input=False,confirmed_release=None,support_verified=None)
