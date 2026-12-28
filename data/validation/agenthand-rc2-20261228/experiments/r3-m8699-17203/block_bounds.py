"""Blockwise empty-ray sufficient test. Never accepts an inconclusive block.

Each block bounds the union of every endpoint hull, plus the largest required
curvature allowance. An inconclusive bound is split until exact per-interval
checks remain. No point in the depth raster is removed or changed.
"""
import numpy as np
from time import monotonic
from itertools import product
from .clear_space import in_sensor,strip_visible,RESERVE


def support_directions():
    raw=np.array([n for n in product(range(-2,3),repeat=3) if max(map(abs,n))==2],float)
    return raw/np.linalg.norm(raw,axis=1,keepdims=True)


DIRECTIONS=support_directions()


def blocks(view,points,frames,margin,projection,deadline):
    intervals=len(margin)
    pad=float(np.max(margin,initial=0.))+RESERVE
    hits=checks=exact=cleared=0
    # Bounding both lenses over the whole group is sufficient. If the
    # composite has too much curvature, defer to its individual strips.
    full=points.reshape(-1,3)
    inside=(in_sensor(full,view.rgb,view.K,view.shape,view.near,pad) and
            in_sensor(full,view.sensor,view.k,view.depth.shape,view.near,pad))
    sensor=(points-view.sensor[:3,3])@view.sensor[:3,:3]
    if sensor[:,:,2].min()<=view.near:return False,dict(reason="near",checked=0)
    uv=(sensor@view.k[:2].T)/sensor[:,:,2,None]
    per_min=uv.min(1)
    per_max=uv.max(1)
    min_z=sensor[:,:,2].min(1)
    max_z=sensor[:,:,2].max(1)
    axis=DIRECTIONS@frames[len(frames)//2].T@view.sensor[:3,:3]
    axis=axis/np.linalg.norm(axis,axis=1,keepdims=True)
    supports=None
    stack=[(0,intervals)]
    while stack:
        if monotonic()>=deadline:
            return False,dict(checked=cleared,reason="budget_exhausted")
        start,end=stack.pop()
        interval=slice(start,end+1)
        bow=float(margin[start:end].max())+RESERVE
        checks+=1
        clear=False
        if inside:
            zlow=float(min_z[interval].min())-bow
            zhigh=float(max_z[interval].max())+bow
            near=per_min[interval].min(0)
            far=per_max[interval].max(0)
            radius=(np.maximum(abs(near-view.k[:2,2]),abs(far-view.k[:2,2]))+np.diag(view.k)[:2])*bow/zlow
            x0,y0=np.floor(near-radius+.5).astype(int)
            x1,y1=np.floor(far+radius+.5).astype(int)+1
            roi=view.depth[y0:y1,x0:x1]
            if roi.size and roi.min()>=zhigh:
                clear=True
            elif roi.size:
                jj,ii=np.nonzero(roi<zhigh)
                if len(ii)<=12000:
                    ray=np.column_stack((ii+x0,jj+y0,np.ones(len(ii))))@np.linalg.inv(view.k).T
                    if supports is None:
                        supports=np.vstack([(sensor[q:q+16]@axis.T).max(1) for q in range(0,len(sensor),16)])
                    planes=np.column_stack((axis,-supports[interval].max(0)))
                    clear=True
                    # All directions are outer bounds; intersection is a
                    # necessary condition, never a collision or a grasp verdict.
                    for k in range(0,len(ray),384):
                        low,high=view._interval(ray[k:k+384],planes,bow+1.e-10)
                        z=roi[jj[k:k+384],ii[k:k+384]]
                        if np.any(np.isnan(low)|np.isnan(high)|((low<=high)&(z<high))):
                            clear=False
                            break
        if clear:
            cleared+=end-start
            continue
        hits+=1
        if end-start>1:
            mid=(start+end)//2
            stack.extend(((start,mid),(mid,end)))
            continue
        exact+=1
        ok,reason=strip_visible(view,points[interval].reshape(-1,3),bow,projection.intersect)
        if not ok:return False,dict(reason=reason,tick=end,checked=cleared,checks=checks,exact=exact)
        cleared+=1
    return cleared==intervals,dict(checked=cleared,checks=checks,exact=exact,subdivisions=hits-exact)

def certify(ws,view,side,boxes,margin,*,projection,axis,deadline):
    report=dict(version="full_native_rays/2",certified=False,checked=0,groups=[],unknown_is_obstacle=True,
                candidate_exemption=False,self_exemption=False,reserve_m=RESERVE,motion_authorized=False)
    if (view.error or not np.isfinite(view.depth).all() or len(boxes)<2 or
         boxes.shape[1:]!=(len(ws.groups[side,"hand"]),8,3) or margin.shape!=(len(boxes)-1,boxes.shape[1])
         or not np.isfinite(boxes).all() or not np.isfinite(margin).all() or margin.min()<0.):
        return dict(report,reason="unsupported")
    report["total"]=int(margin.size)
    pending=[]
    for j in range(boxes.shape[1]):
        if monotonic()>=deadline:return dict(report,reason="budget_exhausted")
        link,hull=projection.vertices(ws,side,j,boxes[0,j])
        frames=axis(boxes[:,j])[0]
        centers=boxes[:,j].mean(1)
        if (not np.allclose(frames.swapaxes(1,2)@frames,np.eye(3),rtol=0.,atol=1.e-7)
                or not np.allclose(np.linalg.det(frames),1.,atol=1.e-7,rtol=0.)):
            return dict(report,reason="invalid link transform")
        local=(hull-centers[0])@frames[0]
        old=(boxes[0,j]-centers[0])@frames[0]
        if (not np.all(abs(local)<=np.abs(old).max(0)+RESERVE/2)
                or not np.allclose(old@frames.swapaxes(-1,-2)+centers[:,None],boxes[:,j],atol=1.e-8,rtol=0.)):
            return dict(report,reason="inconsistent robot geometry")
        # Endpoint checks fail fast but can never grant clearance.
        for i in dict.fromkeys((0,len(boxes)-2)):
            moved=local@frames[i:i+2].swapaxes(-1,-2)+centers[i:i+2,None,:]
            visible,reason=strip_visible(view,moved.reshape(-1,3),float(margin[i,j])+RESERVE,
                                       projection.intersect)
            if not visible:
                return dict(report,reason=reason,tick=i+1,link=link,early_conflict=True)
        pending.append((j,link,local,frames,centers))
    for j,link,local,frames,centers in pending:
        motion=local@frames.swapaxes(-1,-2)+centers[:,None,:]
        ok,item=blocks(view,motion,frames,margin[:,j],projection,deadline)
        report["checked"]+=item["checked"]
        report["groups"].append(dict(link=link,**item))
        if not ok:return dict(report,link=link,reason=item.get("reason","unproven"))
    return dict(report,certified=(monotonic()<deadline and report["checked"]==report["total"]))

def checked(ws,view,side,boxes,margin,*,projection,axis,deadline):
    start=monotonic()
    try:
        report=certify(ws,view,side,boxes,margin,projection=projection,axis=axis,deadline=deadline)
    except (ArithmeticError,RuntimeError,ValueError,KeyError,TypeError,IndexError,AttributeError,np.linalg.LinAlgError) as exc:
        report=dict(certified=False,reason=type(exc).__name__,motion_authorized=False)
    report["elapsed_ms"]=1000*(monotonic()-start)
    return report
