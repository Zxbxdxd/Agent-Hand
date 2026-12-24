"""Small timestamped pose adapter for holding a body and engaging a coaxial part.

The measurement of axial progress is never projected onto a thread or copied
from an action. Coaxiality is a *lateral* guiding assumption only. The caller
uses the uncorrected observation for lift, separation and release evidence.
"""
from collections import deque

import numpy as np

from .common import rigid,scalar,require


class ToolHistory:
    def __init__(self,max_age_s=.080,max_lateral_m=.004,max_transport_m=.016):
        self.max_age=scalar(max_age_s,"max_age",.001,.20)
        self.max_lateral=scalar(max_lateral_m,"registration_budget",.0001,.010)
        self.max_transport=scalar(max_transport_m,"prediction_budget",.0001,.05)
        self.buffer=deque(maxlen=36)
        self.latest=None

    def add(self,t,palm):
        t=scalar(t,"encoder_time",0.)
        require(not self.buffer or t>self.buffer[-1][0],"encoder_clock","stale_observation")
        self.buffer.append((t,rigid(palm)))

    def guide(self,stamp,body,part,*,held,coaxial,predict=True):
        """Transport the last pair rigidly by the measured wrist delta.

        Only a left-hand support with an authorized hold can be propagated.
        A newer pose may be reused when the camera is slower than the hand.
        Every correction is recomputed from the original sample and its own
        encoder timestamp. Do not integrate a correction twice.
        """
        stamp=scalar(stamp,"capture_time",0.)
        require(self.buffer and (self.latest is None or stamp>=self.latest),
                "camera_clock","stale_observation")
        now,current=self.buffer[-1]
        age=now-stamp
        require(-1.e-8<=age<=self.max_age+1.e-8,"pose_timeout","stale_observation",age_s=age)
        b,c=rigid(body),rigid(part)
        distance=0.
        if held and predict and age>1.e-8:
            ts,old=min(self.buffer,key=lambda item:abs(item[0]-stamp))
            require(abs(ts-stamp)<=.001,"unsynchronized_encoder","stale_observation")
            delta=current@np.linalg.inv(old)
            p=delta@b
            distance=float(np.linalg.norm(p[:3,3]-b[:3,3]))
            require(distance<=self.max_transport and np.trace(delta[:3,:3])>=1.+2.*np.cos(.12),
                    "tracking_jump","stale_observation",distance_m=distance)
            b=p
            c=delta@c
        axis=b[:3,2]
        translation=c[:3,3]-b[:3,3]
        tangent=translation-axis*(axis@translation)
        gap=float(np.linalg.norm(tangent))
        if coaxial:
            require(gap<=self.max_lateral,"inconsistent_axis","stale_observation",lateral_m=gap)
            c[:3,3]-=tangent
        self.latest=stamp
        return b,c,dict(age_s=age,lateral_m=gap,compensation_m=distance,axis_guidance=coaxial,
            encoder_transport=held and predict,load_verified=None,pressure_input=False,axial_projection=False)
