"""Supporting directions for short optical escape candidates.

This is a geometric optimization utility, not a visibility override. Every
proposed axis is rechecked on all mesh vertices and both ray endpoints.
"""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def subtract(low,high,initial):
    """Complement of closed occupied intervals, never joining a material gap."""
    if not np.isfinite(low+high) or high<low:
        raise ValueError("invalid ray")
    left=low
    for a,b in sorted(initial):
        if not np.isfinite(a+b) or b<a:raise ValueError("invalid anchor")
        if a>left:yield left,min(a,high)
        left=max(left,b)
        if left>=high:return
    if left<high:yield left,high


def separate(vertices,direction,low,high):
    """Find axes by minimizing the convex maximum of face residuals on a ray."""
    if (len(vertices)<4 or not np.isfinite(vertices).all()
            or not np.isfinite(direction).all() or not np.isfinite(low+high).all()
            or not np.all(high>=low)):raise ValueError("invalid separation sample")
    eq=ConvexHull(vertices).equations
    faces=eq[:,:3]
    axes=[];gaps=[]
    for ii in range(0,len(low),96):
        v=direction[ii:ii+96]
        a=low[ii:ii+96]
        b=high[ii:ii+96]
        slope=v@faces.T
        ids=np.arange(len(v))
        def active(s):
            return np.argmax(slope*s[:,None]+eq[:,3],axis=1)
        first=active(a)
        last=active(b)
        front=slope[ids,first]>=0
        back=slope[ids,last]<=0
        left=a.copy()
        right=b.copy()
        for _ in range(26):
            t=(left+right)*.5
            k=active(t)
            go=slope[ids,k]<0
            left=np.where(go,t,left)
            right=np.where(go,right,t)
        u,w=active(left),active(right)
        dl,dr=slope[ids,u],slope[ids,w]
        axis=dr[:,None]*faces[u]-dl[:,None]*faces[w]
        axis[front]=faces[first[front]]
        axis[back&~front]=faces[last[back&~front]]
        norm=np.linalg.norm(axis,axis=1)
        n=axis/np.maximum(norm[:,None],1.e-15)
        dots=np.einsum('ij,ij->i',n,v)
        h=np.minimum(dots*a,dots*b)-(n@vertices.T).max(1)
        h[norm<1.e-11]=-np.inf
        gaps.append(h)
        axes.append(n)
    return np.vstack(axes),np.concatenate(gaps)


def project(target,rows,limits):
    """Nearest incremental twist in a 6-D halfspace approximation."""
    if not len(rows):return target.copy()
    A=np.concatenate(rows)
    b=np.concatenate(limits)
    objective=lambda u:np.sum((u-target)**2)
    start=np.zeros_like(target)
    res=minimize(objective,start,jac=lambda u:2*(u-target),method="SLSQP",
         constraints=dict(type="ineq",fun=lambda u:b-A@u,jac=lambda u:-A),
         options=dict(ftol=1.e-10,maxiter=40))
    if np.isfinite(res.x).all() and np.max(A@res.x-b)<1.e-7:
        return res.x
    return start


def restrictions(points,eye,n,gap):
    """Support Jacobians in a wrist-centred coordinate frame, angles scaled by 10 cm."""
    scores=points@n.T
    turn=np.cross(points-eye,n[:,None,:])
    upper=np.broadcast_to(n[:,None,:],turn.shape)
    A=np.concatenate((upper,turn/.1),axis=2)
    limits=gap[:,None]+scores.max(0)[:,None]-scores.T
    # The active endpoint constraints are just proposals; an independent
    # exact convex sweep test subsequently rejects any finite-step violation.
    active=limits<.0004+gap[:,None]
    return A[active],limits[active]
