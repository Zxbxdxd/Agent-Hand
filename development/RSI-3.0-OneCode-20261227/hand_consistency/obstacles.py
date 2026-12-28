"""One-exposure provenance tracing for calibrated depth points at a registered start."""
from collections import Counter
import numpy as np
from .sensors import bind,exposure_metrics
from . import rays,shells


def run(root,allow,oven):
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    from rsi_oven2 import palm_geometry as geom
    from rsi_oven2.visibility import exposure_objects
    host=screen.p
    ws=host.workspace
    view=ws.visibility
    obs=exposure_metrics(screen,d)
    candidates=[]
    for side,areas in obs["measurement"].items():
        for group,vals in areas.items():
            for item in vals["closest"]:
                point=np.asarray(item["point"])
                if not any(np.linalg.norm(point-old)<1.e-7 for old in candidates):
                    candidates.append(point)
    mask=np.zeros_like(view.depth,bool)
    for label in exposure_objects(host.image.parent,ws,host.registrations).values():
        mask|=label["mask"]
    raw=view.own&(view.own_z==view.depth)&~mask
    bodies=shells.installed(ws)
    rp=shells.predict(view,bodies,np.eye(4))
    i,j=np.indices(raw.shape)
    rows=[]
    for point in candidates:
        rgb=view.K@(view.rgb[:3,:3].T@(point-view.rgb[:3,3]))
        rgb=rgb[:2]/rgb[2]
        camera=view.sensor[:3,:3].T@(point-view.sensor[:3,3])
        uv=view.k@camera
        uv=uv[:2]/uv[2]
        x,y=np.rint(uv).astype(int)
        if not (0<=x<raw.shape[1] and 0<=y<raw.shape[0]):continue
        # Require the native ray to project to this precise RGB lattice winner.
        ray=np.linalg.inv(view.k)@np.array([x,y,1.])
        hit=ray*view.depth[y,x]
        world=view.sensor[:3,:3]@hit+view.sensor[:3,3]
        check=view.K@(view.rgb[:3,:3].T@(world-view.rgb[:3,3]))
        reproject=check[:2]/check[2]
        same=bool(ws.registered_native[y,x] and np.max(abs(reproject-rgb))<.5000001
                and abs(check[2]-(point-view.rgb[:3,3])@view.rgb[:3,2])<1.e-6)
        held=raw&((abs(i-y)>8)|(abs(j-x)>8))
        row=dict(point=point.tolist(),pixel=[int(x),int(y)],rgb=rgb.tolist(),same=bool(same),mask=bool(mask[y,x]),
                 z=float(view.depth[y,x]),original_own=bool(raw[y,x]),registered=bool(ws.registered_native[y,x]),
                 source_error_mm=1000*float(np.linalg.norm(point-world)),poses=[])
        for k in range(3):
            try:
                correction=np.eye(4)
                if k:
                    correction,_=shells.refine(view,bodies,rp,held,(i//8+j//8)%2==k-1)
                origin=view.sensor[:3,3]+view.sensor[:3,:3]@correction[:3,3]
                axis=view.sensor[:3,:3]@correction[:3,:3]@ray
                pt=origin+axis*view.depth[y,x]
                source={}
                distances=[]
                for n,(name,v,f) in enumerate(bodies):
                    if np.any(pt<v.min(0)-.02) or np.any(pt>v.max(0)+.02):continue
                    _,delta=geom._near_surface(pt[None],v[f],.02)
                    if not len(delta):continue
                    closest=float(np.min(np.linalg.norm(delta,axis=1)))
                    distances.append((closest,name))
                    source[n]=(v,f,None,v.min(0),v.max(0))
                intersections=sorted(geom._shell_hits(source,origin,axis,view.depth[y,x]+.02,view.near))
                item=dict(index=k,nearest=sorted(distances)[:2],
                    intersections=[dict(z=float(depth),label=bodies[slot][0],
                     residual_mm=float(1000*(depth-view.depth[y,x])*np.linalg.norm(axis)),front=bool(sign<0.))
                     for depth,slot,index,sign in intersections[:5]])
                row["poses"].append(item)
            except ValueError as exc:
                row["poses"].append(dict(index=k,reason=str(exc)))
        rows.append(row)
    return dict(frame=counts,observed=rows,method="current native ray plus two independent housing-fit hypotheses",
                review_size=len(getattr(ws,"shell_review",[])),motion_authorized=False,physics_steps=0,robot_output=False)
