"""Differential (internal) coordination at the motor boundary.

A screw lead relates two points fixed to the wrists. All coordinates and
Jacobians below are *robot* kinematics, never the state of a workpiece. The
slow outer loop may report a visual residual. A correction adds to the
existing motor effort once, within a configured fraction of its limits.
"""
from dataclasses import dataclass
from math import pi
import numpy as np

from .common import require


@dataclass(frozen=True)
class CouplingLimits:
    stiffness:float
    damping:float
    max_offset:float=.002
    max_rate:float=.006
    peak_equivalent_N:float=8.
    actuator_fraction:float=.14
    ramp_s:float=.12
    max_age:float=.080

    def __post_init__(self):
        require(all(np.isfinite(v) and v>0 for v in vars(self).values()) and self.actuator_fraction<=1.,
              "invalid_relative_servo")


class AxialServo:
    """A zero-pitch constraint is allowed. No direct port to the world."""
    def __init__(self,limits,lead_m,*,feedback=0.):
        self.limits=limits
        self.pitch=lead_m/(2*pi)
        self.offset=0.
        self.feedback=feedback
        self.gain=0.
        self.fade=False
        self.last=None
        self.separation=0.

    def visual(self,dt,error,age):
        p=self.limits
        if age<0 or age>p.max_age or not np.isfinite(error):
            return False
        change=-dt*np.clip(error*self.feedback,-p.max_rate,p.max_rate)
        self.offset=np.clip(self.offset+change,-p.max_offset,p.max_offset)
        return True

    def correction(self,elapsed,projection,J,angular_J,w,velocity,limit):
        """Map relative hand motion to internal, actuator-limited joint torques.

        J is the derivative of the signed axial separation of two *tool*
        points, including the orientation of the moving support axis. w is
        their measured relative angular velocity around that axis.
        """
        p=self.limits
        slope=(-1. if self.fade else 1.)/p.ramp_s
        self.gain=float(np.clip(self.gain+elapsed*slope,0.,1.))
        self.separation+=elapsed*w*self.pitch
        row=J-self.pitch*angular_J
        error=projection-self.separation-self.offset
        speed=row@velocity
        equivalent=-p.stiffness*error-p.damping*speed
        effort=self.gain*np.clip(equivalent,-p.peak_equivalent_N,p.peak_equivalent_N)*row
        bound=limit*p.actuator_fraction
        scale=max(1.,float(np.max(np.abs(effort)/bound)))
        self.last=(self.gain,error,speed,self.offset,equivalent,scale,float(np.abs(effort/scale).max()))
        return effort/scale
