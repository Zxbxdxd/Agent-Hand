"""Conservative narrow-phase visibility proof for true link hulls on a native raster.

Only the full measured set of rays can prove clearance. No surface or
contact allowance. In particular a palm behind the cup is blocked even
when the grasp candidate names that cup. Missing returns stay unknown.
"""
from __future__ import annotations
from time import monotonic
import numpy as np
from scipy.spatial import QhullError

# Precision allowance applied outwards on every strip.
RESERVE=1.e-5


def in_sensor(points,eye,k,shape,near,pad):
    local=(points-eye[:3,3])@eye[:3,:3]
    front=local[:,2].min()-pad
    if not np.isfinite(local).all() or not front>near:return False
    uv=(local@k[:2].T)/local[:,2,None]
    slope=np.max(abs(uv-k[:2,2]),axis=0)
    margin=(np.diag(k)[:2]+slope)*pad/front
    return bool(np.all(uv.min(0)-margin>=.0) and np.all(uv.max(0)+margin<=np.asarray(shape[::-1])-1.))


def strip_visible(view,world,pad,intersection):
    # Native left and RGB lenses are distinct. Never clear a cropped sweep.
    if not np.isfinite(pad) or pad<0:return False,"pad_uncertain"
    if not in_sensor(world,view.rgb,view.K,view.shape,view.near,pad):return False,"rgb_boundary"
    if not in_sensor(world,view.sensor,view.k,view.depth.shape,view.near,pad):return False,"depth_boundary"
    hits=intersection(view,world,bound=pad)
    if hits is None:return False,"degenerate_hull"
    y,x,lo,hi=hits
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):return False,"nonfinite"
    if len(y):
        depth=view.depth[y,x]
        if np.any(depth<=0):return False,"missing"
        return False,"foreground_depth"
    return True,None


def prove(ws,view,side,boxes,pad,*,deadline,projection,axis):
    """A successful bound is independent of masks, expected contact and material identity."""
    t0=monotonic()
    answer=dict(version="strict-native-hull/1",side=side,certified=False,checked=0,
                reserve_m=RESERVE,unknown_is_obstacle=True,candidate_exemption=False,
                self_exemption=False,motion_authorized=False)
    def fail(why,**data):
        return dict(answer,reason=why,elapsed_ms=(monotonic()-t0)*1000,**data)
    if (view.error or not np.isfinite(view.depth).all() or
            boxes.shape[1:]!=(len(ws.groups[side,"hand"]),8,3) or len(boxes)<2 or
            not np.isfinite(boxes).all() or np.shape(pad)!=(len(boxes)-1,boxes.shape[1])
            or not np.isfinite(pad).all() or np.min(pad)<0):
        return fail("bad_source")
    intervals=len(boxes)-1
    answer.update(total=intervals*boxes.shape[1],intervals=intervals)
    cache={}
    # Fail fast on the opening and final closes; never skip an intervening interval.
    for i in dict.fromkeys((0,intervals-1,intervals//2,*range(intervals))):
        for j in range(boxes.shape[1]):
            if monotonic()>=deadline:return fail("budget_exhausted")
            if j not in cache:
                label,hull=projection.vertices(ws,side,j,boxes[0,j])
                frame=axis(boxes[:,j])[0]
                if (not np.allclose(frame.swapaxes(1,2)@frame,np.eye(3),rtol=0.,atol=1.e-7)
                     or not np.allclose(np.linalg.det(frame),1.,atol=1.e-7,rtol=0.)):
                    return fail("uncertain_axes")
                centers=boxes[:,j].mean(1)
                local=(hull-centers[0])@frame[0]
                old=(boxes[0,j]-centers[0])@frame[0]
                if (not np.all(abs(local)<=np.abs(old).max(0)+RESERVE/2) or
                    not np.allclose(old@frame.swapaxes(-1,-2)+centers[:,None],boxes[:,j],atol=1.e-8,rtol=0.)):
                    return fail("unsupported_shape")
                cache[j]=(label,local,frame,centers)
            label,local,frame,centers=cache[j]
            shift=centers[i:i+2]
            pair=local@frame[i:i+2].swapaxes(-1,-2)+shift[:,None]
            visible,why=strip_visible(view,pair.reshape(-1,3),float(pad[i,j])+RESERVE,projection.intersect)
            answer["checked"]+=1
            if not visible:return fail(why,tick=i+1,link=label)
    if monotonic()>=deadline:return fail("budget_exhausted")
    return dict(answer,certified=answer["checked"]==answer["total"],elapsed_ms=(monotonic()-t0)*1000)


def decline_on_error(*args,**kwargs):
    try:
        return prove(*args,**kwargs)
    except (ArithmeticError,QhullError,ValueError,KeyError,TypeError,IndexError,AttributeError,np.linalg.LinAlgError) as e:
        return dict(certified=False,motion_authorized=False,reason=type(e).__name__)
