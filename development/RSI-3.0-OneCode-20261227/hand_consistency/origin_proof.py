"""A strict negative witness at the current measured opening.

This can defer subsequent candidates in the same fixed view. Absence of
a witness, or any error, cannot declare a usable path.
"""
from time import monotonic
import numpy as np
from scipy.spatial import ConvexHull,QhullError


def line_ball(planes,direction,depth):
    """Largest certified ball centred on this observed ray inside the hull.

    Impose a forward halfspace through the measured depth return as well.
    The displayed radius is a lower bound computed from all support planes.
    """
    faces=planes[:,:3]
    length=np.linalg.norm(faces,axis=1)
    unit=faces/length[:,None]
    b=-planes[:,3]/length
    length_ray=float(np.linalg.norm(direction))
    vector=direction/length_ray
    origin=depth*length_ray
    slope=-(unit@vector)
    slope=np.r_[slope,1.]
    bias=np.r_[b,-origin]
    lower=origin
    upper=origin+1.
    for _ in range(39):
        t=.5*(lower+upper)
        active=int(np.argmin(bias+slope*t))
        if slope[active]>0:lower=t
        else:upper=t
    t=.5*(lower+upper)
    p=t*vector
    radius=min(t-origin,float(np.min(b-unit@p)))-1.e-8
    return dict(point=p.tolist(),z_m=t/length_ray,radius_m=float(radius),observed_m=float(depth))


def first(view,ws,side,measured,projection,*,budget=.105):
    t=monotonic()
    if (not ws.frame or view.error or view is not ws.visibility or side not in ("right","left")
            or not 0.<budget<=.5 or np.shape(measured)!=(len(ws.groups[side,"hand"]),8,3)
            or not np.isfinite(measured).all() or not np.isfinite(view.depth).all()):return None
    try:
        for j,box in enumerate(measured):
            if monotonic()>t+budget:break
            name,world=projection.vertices(ws,side,j,box)
            local=(world-view.sensor[:3,3])@view.sensor[:3,:3]
            if local[:,2].min()<=view.near or not np.isfinite(local).all():continue
            projection_uv=(local@view.k[:2].T)/local[:,2,None]
            start=np.maximum(np.ceil(projection_uv.min(0)),0.).astype(int)
            stop=np.minimum(np.floor(projection_uv.max(0))+1,np.asarray(view.depth.shape[::-1])).astype(int)
            if (start>=stop).any():continue
            roi=np.s_[start[1]:stop[1],start[0]:stop[0]]
            depth=view.depth[roi]
            masked=view.own[roi]&(depth==view.own_z[roi])
            y,x=np.nonzero(~masked&(depth>view.near)&(depth<local[:,2].max()))
            if not len(y):continue
            y+=start[1]
            x+=start[0]
            region=ConvexHull(projection_uv).equations
            keep=np.ones(len(y),bool)
            for a,b,c in region:keep &= (x*a+y*b+c<=1.e-10)
            x,y=x[keep],y[keep]
            if not len(x):continue
            depth=view.depth[y,x]
            angles=np.column_stack((x,y,np.ones(len(y))))@np.linalg.inv(view.k).T
            planes=ConvexHull(local).equations
            # Query only unclassified pixel centres. Clipped or deferred
            # pixels cannot support an early rejection and are not cleared.
            pieces=[view._interval(ray,planes,0.) for ray in np.array_split(angles,1+len(angles)//260)]
            lo,hi=[np.concatenate(chunk) for chunk in zip(*pieces)]
            inside=hi-np.maximum(lo,depth)
            ids=np.flatnonzero(inside>.0005)
            if not len(ids):continue
            for pos in ids[np.argsort(inside[ids])[::-1]][:5]:
                if monotonic()>t+budget:return None
                u,w=int(x[pos]),int(y[pos])
                ray=np.linalg.inv(view.k)@[u,w,1.]
                proof=line_ball(planes,ray,depth[pos])
                if not (np.isfinite(proof["radius_m"]) and proof["radius_m"]>=.00025
                    and proof["z_m"]>depth[pos] and monotonic()<=t+budget):continue
                return dict(schema="measured-opening-obstruction/1",frame_id=ws.frame,side=side,link=name,
                       hull=j,pixel=[u,w],optical_z_m=float(depth[pos]),point_z_m=proof["z_m"],
                       interior_m=proof["radius_m"],kind="unassigned_return",negative_only=True,
                       at_measured_origin=True,physical_collision=None,grasp_permission=False,
                       elapsed_ms=1000.*(monotonic()-t))
    except (ArithmeticError,QhullError,IndexError,ValueError,KeyError,np.linalg.LinAlgError):
        return None
    return None
