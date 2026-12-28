"""Nominal projected hull intersections for ranking only. No permission or replacement mask."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError


def vertices(w,side,index,box):
    """Return the actual convex collision hull of a robot link at an OBB transform."""
    from rsi_oven2.palm_geometry import _box_axes
    m=w.ik.m
    slot=w.groups[side,"hand"][index]
    g=int(w.geom_ids[slot])
    link=m.body(int(m.geom_bodyid[g])).name.split("/")[-1]
    if w.primitives[w.links[slot]] or m.geom_dataid[g]<0:
        return link,box
    mesh=int(m.geom_dataid[g])
    first=int(m.mesh_vertadr[mesh])
    raw=m.mesh_vert[first:first+m.mesh_vertnum[mesh]].astype(float)
    axes=_box_axes(box[None])[0][0]
    off=m.geom_aabb[g,:3]
    if not np.max(np.abs(axes.T@axes-np.eye(3)))<1.e-6:raise ValueError("singular body box")
    local=raw[ConvexHull(raw).vertices]-off
    return link,local@axes.T+box.mean(0)


def intersect(view,world,*,bound=0.):
    local=(world-view.sensor[:3,3])@view.sensor[:3,:3]
    if local[:,2].min()<=view.near+bound:
        return None
    xy=(local@view.k[:2,:].T)/local[:,2,None]
    pad=(np.max(abs(xy-view.k[:2,2]),0)+np.diag(view.k)[:2])*bound/(local[:,2].min()-bound)
    a=np.floor(xy.min(0)-pad+.5).astype(int)
    b=np.floor(xy.max(0)+pad+.5).astype(int)
    if np.any(a<0) or np.any(b>=view.depth.shape[::-1]):
        return None
    i,j=np.mgrid[a[1]:b[1]+1,a[0]:b[0]+1].reshape(2,-1)
    z=view.depth[i,j]
    k=z<local[:,2].max()+bound
    i,j,z=i[k],j[k],z[k]
    if len(i)==0:
        return (i,j,z,z)
    rays=np.column_stack((j,i,np.ones(len(i))))@np.linalg.inv(view.k).T
    try:
        eq=ConvexHull(local).equations
    except QhullError:
        return None
    eq=np.unique(np.round(eq,12),axis=0)
    pieces=[view._interval(ray,eq,bound+1.e-10) for ray in np.array_split(rays,1+len(rays)//256)]
    low,high=[np.concatenate(chunk) for chunk in zip(*pieces)]
    needed=(high>=low)&(high>z)
    return i[needed],j[needed],low[needed],high[needed]


def limits(ws,view,boxes,side,mask):
    counts=dict(self_shadow=0,target_shadow=0,other=0,behind=0,visible_contact=0,missing=0,outside=0)
    parts=[]
    for i,b in enumerate(boxes):
        link,verts=vertices(ws,side,i,b)
        intervals=intersect(view,verts)
        if intervals is None:
            counts["outside"]+=1
            continue
        y,x,lo,hi=intervals
        if not len(y):continue
        z=view.depth[y,x]
        block=lo>z
        own=view.own[y,x]&(view.own_z[y,x]==z)
        registered=mask[y,x]&~own
        counts["self_shadow"]+=int(own.sum())
        counts["target_shadow"]+=int(registered.sum())
        counts["other"]+=int((~registered&~own).sum())
        counts["behind"]+=int((block&registered).sum())
        counts["visible_contact"]+=int((~block&registered).sum())
        counts["missing"]+=int((z<=0).sum())
        parts.append([link,len(y),int((block&registered).sum()),int((~registered&~own).sum())])
    counts["parts"]=parts
    return counts


