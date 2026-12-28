"""A narrow-phase check using only the original measured opening.

Reject missing or unassigned foreground. Test ONE original opening box per
ray against the whole convex strip. No union of disconnected old volumes.
The predicate is stricter at the boundaries than _ExposureCoverage._refine.
"""
from time import monotonic
import numpy as np
from .clear_space import RESERVE,in_sensor


def covered(view,hit,planes):
    if hit is None:return False,"unproven"
    y,x,lo,hi=hit
    if not len(y):return True,None
    z=view.depth[y,x]
    if not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo<=hi)
        and np.isfinite(z).all() and np.all(z>view.near)):
        return False,"missing"
    if not np.all(view.own[y,x] & (view.own_z[y,x]==z)):return False,"unassigned"
    ray=np.column_stack((x,y,np.ones(len(y))))@np.linalg.inv(view.k).T
    a=np.maximum(lo,z)
    use=np.arange(len(z))
    for eq,margin in planes:
        start,stop=view._interval(ray[use],eq,margin)
        ok=(start<=a[use])&(stop>=hi[use])&(start<=stop)&np.isfinite(start)&np.isfinite(stop)
        use=use[~ok]
        if not len(use):return True,None
    return False,"outside_measured_opening"


def piece(view,cloud,pad,planes,projection):
    if not pad>=RESERVE or not np.isfinite(pad):return False,"bad_padding"
    if not (in_sensor(cloud,view.rgb,view.K,view.shape,view.near,pad)
            and in_sensor(cloud,view.sensor,view.k,view.depth.shape,view.near,pad)):
        return False,"outside"
    return covered(view,projection.intersect(view,cloud,bound=pad),planes)


def certify(ws,view,side,boxes,pad,measured,*,projection,axis,deadline):
    t=monotonic()
    note=dict(version="measured-native-hull/1",side=side,certified=False,checked=0,total=int(pad.size),
              reserve_m=RESERVE,unknown_is_obstacle=True,candidate_exemption=False,
              self_exemption=False,measured_opening_only=True,motion_authorized=False,groups=0)
    def done(reason=None,**kw):
        return dict(note,elapsed_ms=1000*(monotonic()-t),reason=reason,**kw)
    if (view.error or side!="right" or not np.isfinite(view.depth).all() or len(boxes)<2 or
            boxes.shape[1:]!=(len(ws.groups[side,"hand"]),8,3) or pad.shape!=(len(boxes)-1,boxes.shape[1])
            or not np.isfinite(boxes).all() or not np.isfinite(pad).all() or pad.min()<0.
            or not np.array_equal(measured,boxes[0])):return done("invalid_origin")
    planes=view._opening(measured)
    for j in range(boxes.shape[1]):
        if monotonic()>=deadline:return done("budget_exhausted")
        label,vertices=projection.vertices(ws,side,j,boxes[0,j])
        frames=axis(boxes[:,j])[0]
        centers=boxes[:,j].mean(1)
        local=(vertices-centers[0])@frames[0]
        old=(boxes[0,j]-centers[0])@frames[0]
        if (not np.allclose(frames.swapaxes(1,2)@frames,np.eye(3),rtol=0.,atol=1.e-7)
                or not np.allclose(np.linalg.det(frames),1.,atol=1.e-7,rtol=0.)
                or not np.all(abs(local)<=np.abs(old).max(0)+RESERVE/2)
                or not np.allclose(old@frames.swapaxes(-1,-2)+centers[:,None],boxes[:,j],atol=1.e-8,rtol=0.)):
            return done("unsupported_shape",link=label)
        path=local@frames.swapaxes(-1,-2)+centers[:,None]
        start,why=piece(view,path[0],RESERVE,planes,projection)
        if not start:return done(why,link=label,tick=0)
        stack=[(0,len(path)-1)]
        while stack:
            if monotonic()>=deadline:return done("budget_exhausted")
            a,b=stack.pop()
            margin=float(np.max(pad[a:b,j]))+RESERVE
            # Every interpolated vertex lies in the convex hull of these
            # endpoint vertices expanded by its recorded interval allowance.
            sample=path[a:b+1].reshape(-1,3)
            if len(sample)>12000 and b-a>1:
                ok,why=False,"split"
            else:
                note["groups"]+=1
                ok,why=piece(view,sample,margin,planes,projection)
            if ok:
                note["checked"]+=b-a
            elif b-a>1:
                mid=(a+b)//2
                stack.extend(((mid,b),(a,mid)))
            else:
                return done(why,link=label,tick=b)
    if monotonic()>=deadline:return done("budget_exhausted")
    note["certified"]=note["checked"]==note["total"] and note["total"]>0
    return done()

def review(ws,view,side,segment,boxes,pad,measured,strict,projection,axis,deadline):
    if (segment!=1 or side!="right" or measured is None or strict.get("certified") is True
            or monotonic()>=deadline or ws.active_review is None):
        return strict
    ctx=ws.active_review
    if (not ctx.get("free") or len(ctx["rows"]) not in (2,3) or
            any(s.get("left") or "pelvis_delta_m" in s for s in ctx["rows"]) or
            ctx["host"].frame!=ws.frame or ctx["host"].latest.get("stale") is not False):
        return strict
    try:
        full=certify(ws,view,side,boxes,pad,measured,
                     projection=projection,axis=axis,deadline=deadline)
    except (ArithmeticError,ValueError,TypeError,IndexError,RuntimeError,KeyError,AttributeError,np.linalg.LinAlgError) as exc:
        return dict(strict,origin_issue=type(exc).__name__)
    full["elapsed_ms"]+=strict.get("elapsed_ms",0.)
    full["strict_first"]=strict.get("reason")
    return full


def hint(view,current,frame,candidate):
    H=np.asarray(current[-1])
    ray=view.sensor[:3,3]-H[:3,3]
    distance=float(np.linalg.norm(ray))
    if not .17<distance<.86 or -H[:3,0]@ray<.79*distance:return None
    return dict(schema="whole-route-ray/1",side="right",candidate=candidate,frame_id=frame,
             unit_world=(ray/distance).tolist(),distance_m=distance,motion_authorized=False,
             full_coverage_required=True)
