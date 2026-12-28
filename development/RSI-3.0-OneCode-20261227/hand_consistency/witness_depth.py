"""Check strictly paired native/RGB traces in a sealed exposure. No admission.

Distinguish terrain from images of a known hand. An RGB winner is
insufficient evidence on its own: it is closer than the unregistered
native ray. Never author a new mask or overwrite recorded ranges.
"""
import numpy as np
from time import monotonic
from . import rays, shells
from .sealed_sweep import checked


def run(root,allow,oven):
    screen,d,counts,rec,arrays,q=checked(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    p=screen.p
    ws=p.workspace
    v=ws.visibility
    own,extra=rays.shell_support(screen,d)
    items=exposure_objects(p.image.parent,ws,p.registrations)
    uv=set()
    t=monotonic()
    for i,b in enumerate(arrays["right_hand_1_boxes"][0]):
        label,xyz=rays.vertices(ws,"right",i,b)
        hit=rays.intersect(v,xyz)
        if hit is None:continue
        y,x,lo,hi=hit
        for j,k in zip(x,y):
            if not own[k,j]:uv.add((int(j),int(k)))
    delta=np.linalg.inv(v.rgb)@v.sensor
    y,x=np.nonzero(v.depth>v.near)
    rays0=np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(v.k).T
    point=(rays0*v.depth[y,x,None])@delta[:3,:3].T+delta[:3,3]
    pixel=np.rint((point@v.K[:2].T)/point[:,2,None]).astype(int)
    pairs={key:[] for key in uv}
    index={key:int(ix)for ix,key in enumerate(zip(x,y)) if key in uv}
    for key,n in index.items():
        use=np.flatnonzero(np.all(pixel==pixel[n],axis=1))
        pairs[key]=list(use[np.argsort(point[use,2])])
    entries=[]
    for key in sorted(uv)[:64]:
        if monotonic()-t>140:break
        if key not in index:continue
        i,j=key
        n=index[key]
        values=[]
        if not ws.registered_native[j,i] and extra[j,i]:
            for dx,dy in ((0.,0.),(.48,0.),(-.48,0.),(0.,-.48),(0.,.48),(-.48,-.48),(-.48,.48),(.48,.48),(.48,-.48)):
                axis=v.sensor[:3,:3]@(np.linalg.inv(v.k)@[i+dx,j+dy,1.])
                hit=ws.exposure_shells.witness(ws.frame,[i,j],v.sensor[:3,3],axis,
                      v.depth[j,i],v.near,.95) or {}
                values.append(dict(offset=[dx,dy],link=hit.get("nearest_link"),face=hit.get("front_face"),
                               gap_mm=hit.get("return_minus_surface_mm")))
        sources=[dict(pixel=[int(x[k]),int(y[k])],rgb_z_m=point[k,2],z_m=v.depth[y[k],x[k]],
                     winner=bool(ws.registered_native[y[k],x[k]]),self_attributed=bool(own[y[k],x[k]]),
                     labels=[label for label,row in items.items() if row["mask"][y[k],x[k]]])for k in pairs[key]]
        entries.append(dict(pixel=key,declared_self=False,measured_native=bool(extra[j,i]),
               present_rgb=bool(ws.registered_native[j,i]),rgb_pixel=pixel[n].tolist(),
               raw=v.depth[j,i],sources=sources,pixel_footprint=values))
    return dict(frame=counts,samples=entries,elapsed_s=monotonic()-t,total=len(uv),physics_steps=0,
                current_only=True,original_mask_changed=False,motion_authorized=False,robot_output=False)
