"""Relative horizontal marker offset for a stationary, initially coaxial pair.

This is an explicit object-specific sensor assumption. It cannot estimate an
axial error or certify engagement. Do not fit while turning or releasing.
"""
import numpy as np
from .common import rigid,require,scalar


class RestOffset:
    """Fixed guidance calibration from distinct pre-contact measurements only."""
    def __init__(self,*,max_offset_m=.0035,max_spread_m=.00035):
        self.limit=scalar(max_offset_m,"max_offset_m",.0001,.008)
        self.scatter=scalar(max_spread_m,"max_spread_m",.00002,.001)
        self.samples=[]
        self.xy=None
        self.record=None

    def observe(self,stamp,body,part):
        require(self.xy is None,"registration_locked")
        stamp=scalar(stamp,"capture_time",0.)
        if self.samples:
            require(stamp>=self.samples[-1][0],"camera_clock","stale_observation")
            if stamp==self.samples[-1][0]:return False
        b,c=rigid(body),rigid(part)
        axis=b[:3,2]
        delta=c[:3,3]-b[:3,3]
        require(axis[2]>.99 and c[:3,2]@axis>.999 and delta[2]>.005,
                "initial_axis_uncertain","stale_observation")
        # Difference of the two observed XY coordinates after removing the
        # expected horizontal component of the observed vertical separation.
        xy=delta[:2]-axis[:2]*(delta[2]/axis[2])
        self.samples.append((stamp,xy,b[:3,3],delta[2]))
        self.samples=self.samples[-9:]
        return True

    def freeze(self,*,coaxial_at_rest):
        require(self.xy is None,"registration_locked")
        require(coaxial_at_rest is True,"coaxial_prior_required","invalid_request")
        require(len(self.samples)>=5 and self.samples[-1][0]-self.samples[0][0]>=.075,
                "insufficient_rest_samples","stale_observation")
        ts,x,p,z=map(np.asarray,zip(*self.samples))
        xy=np.median(x,axis=0)
        spread=float(np.linalg.norm(x-xy,axis=1).max())
        require(np.ptp(z)<self.scatter and np.linalg.norm(p-p[0],axis=1).max()<self.scatter,
                "moving_reference","stale_observation")
        require(spread<=self.scatter and np.linalg.norm(xy)<=self.limit,
                "registration_uncertain","stale_observation")
        self.xy=xy
        self.record=dict(source="static_coaxial_pair",capture_times_s=ts.tolist(),
            correction_world_xy_m=(-xy).tolist(),spread_m=spread,axial_calibration=None,
            for_guidance_only=True,pressure_required=False)
        return self.record

    def correct(self,part):
        require(self.xy is not None,"calibration_unavailable","stale_observation")
        c=rigid(part).copy()
        c[:2,3]-=self.xy
        return c
