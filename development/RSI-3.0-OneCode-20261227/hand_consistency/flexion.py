"""Analytic wrist bend objective for the V2 local candidate solve.

With wrist frame W in the palm and forearm length L, the straight forearm
would put the elbow at W.origin - L * W.x. Its distance from the shoulder
should be close to the upper-arm length. This residual never changes an
admissibility bound, a task contact or the original bimanual IK.
"""
from __future__ import annotations
import numpy as np


def hinge(v,rotation,jleft,targets,upper,local_elbow,band,scale):
    x,y,z=offset=rotation@local_elbow
    jac=np.array([[0.,z,-y],[-z,0.,x],[y,-x,0.]])@jleft
    dist_vec=v+offset-targets
    magnitudes=np.linalg.norm(dist_vec,axis=1)
    error=magnitudes-upper
    active=abs(error)>band
    weights=scale*np.sqrt(len(targets))
    residual=(error-np.clip(error,-band,band))/weights
    derivative=np.zeros((len(targets),12))
    good=active&(magnitudes>1.e-8)
    derivative[good,:3]=dist_vec[good]/(magnitudes[good,None]*weights)
    derivative[:,3:6]=derivative[:,:3]@jac
    return residual,derivative


def conditioned(parent,mount,fore,*,band,scale):
    from rsi_agent_hand.fit import pose_at,left_jac
    if not (.03<=band<=.1 and .001<=scale<=.015 and .06<=fore<.5):
        raise ValueError("unbound flexion parameters")
    wrist=np.linalg.inv(np.asarray(mount,float))
    elbow=wrist[:3,3]-fore*wrist[:3,0]

    class WristFit(parent):
        def evaluate(self,x):
            super().evaluate(x)
            state,r,j=self.last
            a=self.reach
            residual,jac=hinge(self.p.center+x[:3],pose_at(self.p,x)[:3,:3],left_jac(x[3:6]),
                 a["shoulder"],a["length"]-fore,elbow-self.p.focus,band,scale)
            self.last=state,np.r_[r,residual],np.vstack((j,jac))
            return self.last[1]
        def solve(self):
            t,f,info=super().solve()
            info["orientation_cost"]=dict(implementation="wrist-straightness/1",kind="soft",band_m=band,scale_m=scale,
                forearm_m=float(fore),changes_bounds=False)
            return t,f,info
    return WristFit
