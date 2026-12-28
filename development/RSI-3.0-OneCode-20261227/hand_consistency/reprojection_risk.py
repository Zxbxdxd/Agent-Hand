"""Predict occlusion in a dual-imager registration from the declared robot alone.

No simulated scene render, additional measurement, or planner mask is made.
The return value is never used to remove a sample from any observed cloud.
"""
from time import monotonic
import numpy as np
from . import shells
from .sealed_sweep import checked
from .geometry_projection import vertices,intersect


def order(view,uv,z):
    """Find conflicting forward projections. Only relative lens geometry matters."""
    uv=np.asarray(uv,dtype=float)
    z=np.asarray(z,dtype=float)
    if (uv.shape!=(len(z),2) or not np.isfinite(uv).all() or not np.isfinite(z).all()
         or not np.all(z>view.near)):raise ValueError("invalid optical hypothesis")
    rays=np.column_stack([uv,np.ones(len(z))])@np.linalg.inv(view.k).T
    relative=np.linalg.inv(view.rgb)@view.sensor
    points=(rays*z[:,None])@relative[:3,:3].T+relative[:3,3]
    projection=points@view.K.T
    valid=points[:,2]>view.near
    pix=np.rint(projection[:,:2]/np.where(valid,projection[:,2],1.)[:,None]).astype(int)
    valid&=((pix>=0)&(pix<np.asarray(view.shape[::-1]))).all(1)
    keep=np.zeros(len(z),bool)
    key=pix[valid,1]*view.shape[1]+pix[valid,0]
    unique,inv,n=np.unique(key,return_counts=True,return_inverse=True)
    inv=inv.reshape(-1)
    foreground=np.full(len(unique),np.inf)
    np.minimum.at(foreground,inv,points[valid,2])
    keep[valid]=foreground[inv]>=points[valid,2]
    return keep,valid,int((n>1).sum())


def forecast(view,skin,*,target=None):
    ref,owners,normals,work=shells.predict(view,skin,np.eye(4))
    y,x=np.nonzero(owners>=0)
    z=ref[y,x]
    labels=np.array([s for s,_,_ in skin])[owners[y,x]]
    hand=np.array([s.startswith("right_")and "wrist" not in s and "elbow" not in s for s in labels])
    keep,bounds,duplicates=order(view,np.column_stack([x,y]),z)
    hidden=(~keep)&bounds&hand
    missing=set((int(i),int(j)) for i,j in zip(x[hidden],y[hidden]))
    rays=np.column_stack([x,y,np.ones(len(x))])@np.linalg.inv(view.k).T
    incidence=-np.einsum("ij,ij->i",normals[y,x],rays)/np.linalg.norm(rays,axis=1)
    joint=int(((owners>=0)&target).sum()) if target is not None else None
    return missing,dict(target_overlap=joint,across_all=duplicates,visible_hand=int(hand.sum()),fov_loss=int((~bounds&hand).sum()),
         self_occlusion=int(hidden.sum()),grazing_01=int((hand&(incidence<.10)).sum()),
         grazing_02=int((hand&(incidence<.2)).sum()),test_pairs=work)


def run(root,allow,oven):
    screen,d,frame,rec,arrays,request=checked(root,allow,oven)
    ws=screen.p.workspace
    v=ws.visibility
    initial=arrays["right_hand_1_boxes"][0]
    start=monotonic()
    observed=set()
    contact=set()
    unknown=set()
    for j,b in enumerate(initial):
        _,verts=vertices(ws,"right",j,b)
        hit=intersect(v,verts)
        if hit is None:continue
        y,x,lo,hi=hit
        for u,w in zip(x,y):
            key=int(u),int(w)
            contact.add(key)
            if not ws.registered_native[w,u]:observed.add(key)
            if not v.own[w,u] or v.own_z[w,u]!=v.depth[w,u]:unknown.add(key)
    skin=[s for s in shells.installed(ws)if s[0].startswith("right_")]
    predicted,info=forecast(v,skin)
    y,x=np.nonzero((v.depth>v.near)&(v.depth<3.5))
    keep,valid,n=order(v,np.column_stack([x,y]),v.depth[y,x])
    in_raw=set((int(i),int(j))for i,j in zip(x[~keep&valid],y[~keep&valid]))
    return dict(frame=frame,scope="mask_geometry_only",model=info,observed_native_missing=len(observed),
             unassigned=len(unknown),registered_but_unassigned=len(unknown-observed),
             compared=len(contact),near_hand_estimate=len(contact&predicted),
             exact_pixel_hits=len(observed&predicted),independent_forward_conflicts=len(contact&in_raw),
             repeated_source=len(in_raw&observed),elapsed_s=monotonic()-start,physics_steps=0,
             motion_authorized=False,additional_exposures=0)
