"""Supplement a skipped *planning* Jacobian from the same two robot meshes.

Only a vanishing unsigned query with a proven positive separation can
contribute. Full original feasibility and recheck remain downstream. Does
not issue motion, modify any gain, change a model or certify a plan.
"""
from itertools import combinations
import numpy as np
from .distance import cloud


def closest_simplex(first,second):
    pts=second-first
    best=None
    for k in range(1,min(4,len(pts))+1):
        for ids in combinations(range(len(pts)),k):
            subset=np.asarray(ids)
            y=pts[subset]
            if k==1:weights=np.array([1.])
            else:
                q=np.linalg.lstsq((y[1:]-y[0]).T,-y[0],rcond=None)[0]
                weights=np.r_[1.-q.sum(),q]
                if not np.isfinite(weights).all() or weights.min()<-1.e-11:continue
                weights=np.maximum(0.,weights)
                weights/=weights.sum()
            a,b=weights@first[subset],weights@second[subset]
            e=b-a
            size=float(e@e)
            if best is None or size<best[0]:
                best=size,a,b,subset[weights>1.e-13]
    if not best:raise ValueError("degenerate closest simplex")
    return best[1:]


def bracket(A,B,bound=.006):
    """Closest-pair witnesses from convex combinations and all-vertex support."""
    if (A is None or B is None or A.ndim!=2 or B.ndim!=2 or A.shape[1:]!=(3,) or B.shape[1:]!=(3,) or
         min(len(A),len(B))<4 or not np.isfinite(A).all() or not np.isfinite(B).all()):return None
    a,b=A.mean(0),B.mean(0)
    first=np.empty((0,3))
    second=np.empty((0,3))
    for i in range(48):
        delta=b-a
        size=float(np.linalg.norm(delta))
        if not np.isfinite(size) or size<=1.e-8:return None
        n=delta/size
        x=A[np.argmax(A@n)]
        y=B[np.argmin(B@n)]
        lower=float(np.min(B@n)-np.max(A@n))
        if lower>=bound:return None
        if 0.<lower<=size+1.e-12 and size-lower<=1.e-7:
            if not np.allclose(a+n*size,b,atol=1.e-10,rtol=0.):return None
            return dict(normal=n,ends=np.r_[a,b],lower=lower,upper=size,iterations=i+1)
        first=np.vstack((first,x))
        second=np.vstack((second,y))
        a,b,idx=closest_simplex(first,second)
        first,second=first[idx],second[idx]
    return None


def supplement(base,*,observe=False):
    class Inspect(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.audit=dict(calls=0,zero=0,identified=0,restored=0,unique=[],watch_only=observe)

        def penalize(self,ik,hessian,gradient):
            import mujoco as mj
            super().penalize(ik,hessian,gradient)
            m,d=ik.m,ik.scratch
            active=set()
            vacant={}
            seen=set()
            self.audit["calls"]+=1
            for hull in self.hulls:
                for a,b in hull.close_pairs(d,.004):
                    a,b=sorted((int(a),int(b)))
                    if (a,b) in seen:continue
                    seen.add((a,b))
                    initial=min(self.margin,self.initial.get((a,b),self.margin))
                    ramp=1.-(1.-self.progress)**2 if initial<0. else self.progress
                    margin=initial+ramp*(self.margin-initial)
                    ends=np.empty(6)
                    gap=mj.mj_geomDistance(m,d,a,b,self.margin+.002,ends)
                    if gap>=margin:continue
                    i,j=int(m.geom_bodyid[a]),int(m.geom_bodyid[b])
                    key=tuple(sorted((i,j)))
                    if abs(gap)>=1.e-10:
                        active.add(key)
                        continue
                    if gap!=0. or margin<=0. or not (m.body_rootid[i]==m.body_rootid[j]==ik.root):continue
                    self.audit["zero"]+=1
                    try:witness=bracket(cloud(m,d,a),cloud(m,d,b),margin)
                    except (ValueError,ArithmeticError,np.linalg.LinAlgError):continue
                    if not witness or witness["upper"]>=margin:continue
                    strength=margin-witness["upper"]
                    self.audit["identified"]+=1
                    if len(self.audit["unique"])<8:
                        self.audit["unique"].append(dict(pair=[a,b],mm=witness["upper"]*1000.,
                              tolerance_mm=margin*1000.,progress=self.progress))
                    if key not in vacant or strength>vacant[key][0]:
                        vacant[key]=(strength,i,j,witness["ends"],witness["normal"])
            if observe:return
            for key,(target,i,j,ends,normal) in vacant.items():
                if key in active:continue
                # Same posture objective as the released planning IK. Use
                # separate scratch Jacobians to prevent mutating its cache.
                A=np.empty((3,m.nv))
                B=np.empty_like(A)
                mj.mj_jac(m,d,A,None,ends[:3],i)
                mj.mj_jac(m,d,B,None,ends[3:],j)
                row=normal@(B[:,ik.V]-A[:,ik.V])
                if not np.isfinite(row).all():raise ValueError("unverified separation differential")
                hessian+=5.5**2*np.outer(row,row)
                gradient+=5.5**2*row*min(.02,target)
                self.audit["restored"]+=1

    return Inspect
