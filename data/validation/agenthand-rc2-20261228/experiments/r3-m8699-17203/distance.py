"""Separation proof on two collision hulls. No world/scene query and no policy threshold here."""
import numpy as np


def cloud(model,data,geom):
    mesh=int(model.geom_dataid[geom])
    if mesh<0 or int(model.geom_type[geom])!=7:
        return None
    i=int(model.mesh_vertadr[mesh])
    raw=model.mesh_vert[i:i+int(model.mesh_vertnum[mesh])]
    if not len(raw):
        return None
    return raw @ data.geom_xmat[geom].reshape(3,3).T + data.geom_xpos[geom]


def support_gap(a,b,n):
    """Min projected distance of the convex hulls, a lower bound on Euclidean separation."""
    return float(np.min(b @ n)-np.max(a @ n))


def prove(a,b, *, iterations=32, stop=None):
    if a is None or b is None:
        return None
    if not all(np.isfinite(x).all() for x in (a,b)):
        return None
    axis=b.mean(0)-a.mean(0)
    best=None
    for step in range(iterations):
        norm=float(np.linalg.norm(axis))
        if norm<1.e-12:
            break
        unit=axis/norm
        p=a[np.argmax(a @ unit)]
        r=b[np.argmin(b @ unit)]-p
        gap=float(unit @ r)
        if best is None or gap>best[0]:
            best=(gap,unit.copy(),step+1)
        if stop is not None and gap>stop:
            break
        step_vec=r-axis
        dot=float(step_vec@step_vec)
        if dot<1.e-24:
            break
        alpha=min(1., max(0.,-float(step_vec @ axis)/dot))
        if alpha<1.e-12:
            break
        axis=axis+alpha*step_vec
    if best is None:
        return None
    # Repeat the bound using every vertex and a normalized direction. The
    # iteration above only proposes a witness. It cannot declare separation.
    n=best[1]/np.linalg.norm(best[1])
    gap=support_gap(a,b,n)
    if not np.isfinite(gap):
        return None
    return dict(normal=n.tolist(),bound_m=gap,vertices=[len(a),len(b)],rounds=best[2])


def certificate(model,data,i,j):
    a,b=cloud(model,data,i),cloud(model,data,j)
    if a is None or b is None:
        return None
    reference=data.geom_xpos[i]
    return interval(a-reference,b-reference)

# The original public hull check reports gaps below 5 mm, and rejects inside
# 0.5 mm. We can prune a pair only if even its lower bound exceeds the entire
# reporting band. Rounding allowance is charged against the bound.
REPORT = .005
ROUNDING = .000010
VERSION = "robot-hull-witness/1"


def separation(model, data, i, j):
    if (i == j or int(model.geom_type[i]) != 7 or int(model.geom_type[j]) != 7):
        return None
    poses=[]
    names=[]
    for k in (i,j):
        member=model.body(int(model.geom_bodyid[k])).name
        if not member or not member.startswith("robot_1/"):
            return None
        rot=data.geom_xmat[k].reshape(3,3)
        if (not np.isfinite(rot).all() or np.max(np.abs(rot.T@rot-np.eye(3)))>1.e-8
                or abs(np.linalg.det(rot)-1.)>1.e-8):
            return None
        names.append(member)
        poses.append([data.geom_xpos[k].tolist(),rot.tolist()])
    value=certificate(model,data,i,j)
    if value is None:
        return None
    pad=sum(abs(float(getattr(model,k)[a])) for k in ("geom_margin","geom_gap") for a in (i,j))
    budget=ROUNDING+pad
    bound=value["bound_m"]-budget
    if not np.isfinite(bound) or not np.isfinite(value["upper_m"]):
        return None
    return dict(value,geometry_ids=[int(i),int(j)],links=names,poses=poses,raw_m=0.,
                padding_m=budget,certified_lower_m=bound,report_m=REPORT,
                proven_outside=bool(bound>REPORT),
                bounded_positive=bool(bound>.0005 and value["upper_m"]-value["bound_m"]<=1.e-6),
                version=VERSION)


def guarded(base):
    """Plug into the two planning hull readers. No change to scene collisions, IK, or policy."""
    class CertifiedHull(base):
        def __init__(self, *args, **kwargs):
            self.witnesses=[]
            self.reads=0
            super().__init__(*args, **kwargs)

        def gaps(self, q):
            self.reads+=1
            original=super().gaps(q)
            if not original:
                return original
            kept={}
            for (i,j),value in original.items():
                if not np.isfinite(value):
                    raise ValueError("nonfinite robot-only CAD distance")
                if value == 0.:
                    # Use exactly the same FK sample as the original query.
                    proof=separation(self.ik.m,self.ik.scratch,int(i),int(j))
                    if proof is not None:
                        if len(self.witnesses)<128:
                            self.witnesses.append(dict(proof,query=self.reads))
                        if proof["proven_outside"]:
                            continue
                        if proof["bounded_positive"]:
                            # Retain the close pair and pass its conservative *lower*
                            # distance to the unchanged margin test.
                            value=proof["certified_lower_m"]
                kept[i,j]=value
            return kept
    return CertifiedHull

def _minimum(simplex):
    """Closest point to the origin on a simplex, reducing to its active face."""
    from itertools import combinations
    best=(np.inf,None,None)
    for count in range(1,min(4,len(simplex))+1):
        for ids in combinations(range(len(simplex)),count):
            pts=simplex[list(ids)]
            if count==1:
                weights=np.ones(1)
            else:
                cols=(pts[1:]-pts[0]).T
                sol=np.linalg.lstsq(cols,-pts[0],rcond=None)[0]
                weights=np.r_[1.-sum(sol),sol]
                if np.min(weights)<-1.e-12:
                    continue
                weights=np.maximum(weights,0.)
                weights/=weights.sum()
            y=weights@pts
            d=float(y@y)
            if d<best[0]:
                best=d,y,pts[weights>0]
    return best[1:]


def interval(a,b):
    """Bracket the distance between two convex mesh hulls.

    Every primal point is an actual convex combination of vertex differences.
    Every dual bound is a full-vertex separating plane. A loose or missing
    bracket never certifies clearance. No MuJoCo query settings change.
    """
    direction=b.mean(0)-a.mean(0)
    pts=np.empty((0,3))
    bound=-np.inf
    hi=np.inf
    witness=None
    for _ in range(48):
        size=np.linalg.norm(direction)
        if not np.isfinite(size) or size<1.e-12:
            break
        axis=direction/size
        h=b[np.argmin(b@axis)]-a[np.argmax(a@axis)]
        value=float(axis@h)
        if value>bound:
            bound=value
            witness=axis
        direction,pts=_minimum(np.vstack([pts,h]))
        hi=min(hi,float(np.linalg.norm(direction)))
        if hi < .0005 or hi-bound < 1.e-7:
            break
    if witness is None:
        return None
    n=witness/np.linalg.norm(witness)
    lo=support_gap(a,b,n)
    if not np.isfinite(hi) or not np.isfinite(lo) or lo>hi+1.e-12:
        return None
    return dict(normal=n.tolist(),bound_m=lo,upper_m=hi,vertices=[len(a),len(b)],rounds=_+1)
