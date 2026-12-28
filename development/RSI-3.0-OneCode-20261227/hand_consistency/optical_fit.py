"""Single-frame silhouette cost for local hand proposals.

The front is the actual calibrated, named, uniquely registered lens data.
Rays extend the cost backwards into occluded space, never towards the lens.
No inferred surface is supplied to the robot, perception or the safety checks.
"""
from __future__ import annotations
import hashlib
import numpy as np


def planes(points,eye,*,shadow=.165):
    """Outer support planes of a measured patch and its possible occlusion."""
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<24 or not np.isfinite(points).all()
        or eye.shape!=(3,) or not np.isfinite(eye).all() or not .05<=shadow<=.3):
        raise ValueError("unbound silhouette")
    line=points-eye
    depth=np.linalg.norm(line,axis=1)
    if depth.min()<.05:raise ValueError("camera/patch overlap")
    line/=depth[:,None]
    # Deterministic directions. Dense sampling around the camera tangent
    # distinguishes an exposed contour from material merely behind it.
    toward=eye-points.mean(0)
    toward/=np.linalg.norm(toward)
    basis=np.eye(3)[np.argmin(abs(toward))]
    a=np.cross(basis,toward)
    a/=np.linalg.norm(a)
    b=np.cross(toward,a)
    theta=np.arange(32)*np.pi/16.
    tangent=np.cos(theta[:,None])*a+np.sin(theta[:,None])*b
    normals=np.vstack(
        [tangent+t*toward for t in (0.,.062,.15,.40,1.,2.5)]+[toward[None],np.eye(3),-np.eye(3)])
    normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    hull=np.vstack((points,points+line*shadow))
    support=(hull@normals.T).max(0)
    return normals,support


def measured(view,mask,transform):
    mask=np.asarray(mask,bool)
    if mask.shape!=view.depth.shape or view.error:raise ValueError("wrong optical frame")
    use=mask&~view.own&(view.depth>view.near)&(view.depth<3.5)
    y,x=np.nonzero(use)
    raw=view.depth[y,x]
    rays=np.column_stack((x,y,np.ones_like(x)))@np.linalg.inv(view.k).T
    relative=np.linalg.inv(np.asarray(transform))@view.sensor
    origin=relative[:3,3]
    points=(raw[:,None]*rays)@relative[:3,:3].T+origin
    A,b=planes(points,origin)
    return A,b,dict(points=len(points),basis="single_native_frame",
                       support_sha256=hashlib.sha256(np.ascontiguousarray(np.c_[A,b],dtype="<f8").tobytes()).hexdigest(),
                       grants_visibility=False,pose_changed=False)


def penalty(points,normals,support):
    gap=points@normals.T-support
    features=gap.argmax(axis=1)
    return gap[np.arange(len(points)),features],normals[features]


def configured(parent,surface,*,scale,margin):
    from rsi_agent_hand.fit import derivative,pose_at,left_jac,minima
    if not (.00045<=scale<=.01 and 0<=margin<=.0025):raise ValueError("silhouette budget")
    directions,support,info=surface
    class OpticalFit(parent):
        def evaluate(self,x):
            super().evaluate(x)
            state,r,j=self.last
            hand=self.hand
            pose=pose_at(self.p,x)
            R=pose[:3,:3]
            vertices=hand.at(*self.local)
            points=vertices@R.T+pose[:3,3]
            gap,n=penalty(points,directions,support)
            idx=minima(gap,self.ranges)
            B=derivative(hand,vertices[idx],self.group,R,(vertices[idx]-self.p.focus)@R.T,left_jac(x[3:6]))
            jac=np.einsum("ij,ijk->ik",n[idx],B)
            z=gap[idx]-margin
            residual=np.minimum(z,0.)/scale
            jac*=((z<0)/scale)[:,None]
            self.last=(state,np.r_[r,residual],np.vstack((j,jac)))
            return self.last[1]
        def solve(self):
            t,f,details=super().solve()
            details.update(silhouette=dict(info,scale_m=scale,margin_m=margin))
            return t,f,details
    return OpticalFit
