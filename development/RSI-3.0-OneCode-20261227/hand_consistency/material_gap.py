"""Are apparent opening conflicts internal to the installed hand shell?

Diagnostic only. A mesh interior is not used as authorization, as coverage
of any outside interval, or as an inferred object measurement.
"""
from __future__ import annotations
from collections import Counter
from time import monotonic
import numpy as np

from . import shells
from .columns import opening_grid
from .geometry_projection import vertices,intersect
from .sealed_sweep import checked
from .gap_types import classify


def topology(x,f):
    points,ix=np.unique(x,axis=0,return_inverse=True)
    faces=ix.reshape(-1)[f]
    a,b,c=points[faces].transpose(1,0,2)
    area2=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    ab=np.concatenate([faces[:,[j,(j+1)%3]] for j in range(3)])
    edge=np.sort(ab,axis=1)
    unique,idx,counts=np.unique(edge,axis=0,return_counts=True,return_inverse=True)
    signs=np.bincount(idx.reshape(-1),weights=np.sign(ab[:,0]-ab[:,1]))
    volume=np.einsum("ij,ij->",a,np.cross(b,c))/6.
    return dict(vertices=len(x),faces=len(f),volume_cm3=volume*1e6,
                singular=int((area2<1.e-16).sum()),open_edges=int((counts!=2).sum()),
                unbalanced=int((signs!=0).sum()))


def depths(pts,faces,vec):
    """Log explicitly intersected triangles on a few measured bearings."""
    pts=np.asarray(pts,float)
    xyz=pts[faces]
    front=xyz[:,:,2].min(1)
    uv=xyz[:,:,:2]/xyz[:,:,2,None]
    low=uv.min(1)
    high=uv.max(1)
    hits=[]
    for ray in vec:
        active=np.all((low<=ray[:2]+1.e-10)&(high>=ray[:2]-1.e-10),axis=1)&(front>0.)
        prim=xyz[active]
        if not len(prim):
            hits.append([])
            continue
        a=prim[:,0]
        e=prim[:,1]-a
        h=prim[:,2]-a
        n=np.cross(e,h)
        denom=n@ray
        cross=np.cross(ray,a)
        with np.errstate(divide="ignore",invalid="ignore"):
            u=-np.einsum('ij,ij->i',cross,h)/denom
            w=np.einsum('ij,ij->i',cross,e)/denom
            z=np.einsum('ij,ij->i',n,a)/denom
        valid=(np.abs(denom)>1.e-14)&(u>=-1.e-10)&(w>=-1.e-10)&(u+w<1.+1.e-10)&(z>.045)
        hits.append(sorted((float(z[k]),int(np.sign(denom[k]))) for k in np.flatnonzero(valid)))
    return hits


def run(root,allow,oven):
    screen,d,counts,rec,arrays,request=checked(root,allow,oven)
    ws=screen.p.workspace
    v=ws.visibility
    initial=arrays["right_hand_1_boxes"][0]
    tips=[vertices(ws,"right",j,b) for j,b in enumerate(initial)]
    H=np.asarray(request["assessed"]["fk"]["right"])
    toward=H[:3,0].copy()
    if toward@(v.sensor[:3,3]-H[:3,3])<0:toward*=-1
    anchors=opening_grid(v,initial)
    rays=[]
    for label,xyz in tips:
        hit=intersect(v,np.vstack([xyz,xyz+.052*toward]),bound=.00001)
        if hit is None:continue
        y,x,lo,hi=hit
        for i,j,a,b in zip(y,x,lo,hi):
            z=v.depth[i,j]
            for category,extent,spans in classify(i*v.depth.shape[1]+j,z,a,b,anchors):
                rays.append(dict(link=label,uv=[int(j),int(i)],z=z,movement=[a,b],type=category,
                     extent=extent,first=spans[0][0] if spans else None,inside=spans,braid=[]))
    t=monotonic()
    predicted=shells.installed(ws)
    tests=sorted(rays,key=lambda t:t["extent"],reverse=True)[:350]
    topology_data={}
    if tests:
        bearing=np.array([[*t["uv"],1.]for t in tests])@np.linalg.inv(v.k).T
        for number,(name,xyz,faces) in enumerate(predicted):
            if monotonic()>t+120:break
            if not name.startswith('right_'):continue
            local=(xyz-v.sensor[:3,3])@v.sensor[:3,:3]
            key=str(number)+"-"+name
            profile=depths(local,faces,bearing)
            if not any(profile):continue
            topology_data[key]=topology(xyz,faces)
            for element,hits in zip(tests,profile):
                for z,sign in hits:
                    element["braid"].append((z,sign,key))
    stats=Counter()
    surfaces=Counter()
    for probe in tests:
        hits=sorted(probe["braid"])
        if len(hits)<2 or hits[0][1]!=-1 or hits[1][1]!=1:
            stats["unresolved"]+=1
            continue
        z=probe["z"]
        first=probe["first"]
        name=hits[0][2]
        surfaces[name]+=1
        if abs(hits[0][0]-z)>.003:stats["front_mismatch"]+=1
        elif not first or hits[1][0]<first:stats["air_gap"]+=1
        elif hits[0][0]>z:stats["bearing_mismatch"]+=1
        elif hits[1][2]!=name:stats["mixed"]+=1
        else:stats["consistent_interior"]+=1
    return dict(frame=counts,scope="diagnostic",robot_output=False,physics_steps=0,motion_authorized=False,
         comparisons=len(rays),examined=len(tests),counts=dict(stats),foreground=dict(surfaces),
         topology=topology_data,examples=tests[:5]+tests[len(tests)//2:len(tests)//2+2],elapsed_s=monotonic()-t)
