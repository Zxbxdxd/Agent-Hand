"""Compare kinematic departures with the original live eligibility left in place.

For diagnosis only. Extra shells and native-ray association counts are
reported separately and do not change the status of any preflight.
"""
from time import monotonic
from collections import Counter
import numpy as np
from .nominal import solve,traces
from .volume_comparison import installed
from .geometry_projection import vertices,intersect
from .columns import opening_grid
from .rays import shell_support
from .gap_types import classify
from .clear_space import in_sensor


def analyze(view,pieces,padding,basis,own,extra,protected,*,deadline):
    raw=Counter()
    reason=Counter()
    witness={}
    largest=0.
    covered=0
    for index,(name,paths) in enumerate(pieces):
        if monotonic()>=deadline:
            return dict(complete=False,covered=covered)
        xyz=np.vstack(paths)
        pad=padding[index]+.000010
        if not in_sensor(xyz,view.rgb,view.K,view.shape,view.near,pad):
            raw["rgb_boundary"]+=1
        hit=intersect(view,xyz,bound=pad)
        if hit is None:
            raw["unsupported"]+=1
            continue
        y,x,lo,hi=hit
        for i,j,a,b in zip(y,x,lo,hi):
            z=view.depth[i,j]
            if z<=view.near or protected[i,j] or not (own[i,j] or extra[i,j]):
                raw["unknown"]+=1
            if not own[i,j]:raw["outside_original_self"]+=1
            key=i*view.depth.shape[1]+j
            spans=basis.get(int(key),[])
            if any(l<=max(z,a) and r>=b for l,r in spans):
                covered+=1
                continue
            raw["outside_single"]+=1
            for why,distance,spans in classify(key,z,a,b,basis):
                raw[why]+=1
                reason[name]+=1
                if distance>largest:
                    witness=dict(why=why,original=bool(own[i,j]),native=bool(extra[i,j]),pixel=[int(j),int(i)],
                           z=z,movement=[a,b],measured=spans,mm=1000*distance,name=name)
                    largest=distance
    return dict(complete=True,counts=dict(raw),by_link=dict(reason),witness=witness,covered=covered)


def moving(ws,boxes,margin,*,extend=False):
    from rsi_oven2.palm_geometry import _box_axes
    from scipy.spatial import ConvexHull
    shell=installed(ws,boxes[0]) if extend else []
    pieces=[]
    offsets=[]
    for j,b in enumerate(boxes[0]):
        name,cloud=vertices(ws,"right",j,b)
        center=boxes[:,j].mean(1)
        axes=_box_axes(boxes[:,j])[0]
        def points(x):
            return (x-center[0])@axes[0]@axes.swapaxes(-1,-2)+center[:,None]
        pieces.append((name,points(cloud)))
        offsets.append(float(np.max(margin[:,j])))
        for label,world,obb in shell:
            if name==label:
                pieces.append((label+"_shell",points(world)))
                # This is an optimistic screen. A real check must bound
                # the shell itself, not borrow another surface's radius.
                offsets.append(float(np.max(margin[:,j])))
    first=boxes[0]
    if extend:first=np.concatenate((first,np.stack([b for _,_,b in shell])))
    return first,pieces,np.asarray(offsets)


def run(root,allow,oven):
    screen,d,note,engine,c,orig,evaluate=solve(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    p=screen.p
    ws=p.workspace
    v=ws.visibility
    state=screen.robot
    H=np.asarray(state["hands"]["right"]["fk"])
    direction=H[:3,0].copy()
    if direction@(v.sensor[:3,3]-H[:3,3])<0:direction*=-1
    labels=exposure_objects(p.image.parent,ws,p.registrations)
    protected=np.zeros_like(v.depth,bool)
    for item in labels.values():protected |= item["mask"]
    source,extra=shell_support(screen,d)
    t=monotonic()
    rows=[]
    track=[]
    traces(screen,track)
    for mm in (77.,66.,52.,88.,41.,97.):
        if monotonic()>t+145:break
        row=dict(travel_mm=mm)
        rows.append(row)
        step=dict(seconds=1.32,right=dict(use_measured=True,express="world",delta_m=(direction*.001*mm).tolist()))
        track.clear()
        try:
            raw=evaluate([step])
            row.update({key:raw[key] for key in ("issues","motion_type","wrist_mm","hits","feasible","tilt_margin_deg")})
            hand=next(z for z in track if z["side"]=="right" and z["link"]=="hand")
            boxes=hand["boxes"]
            row["comparisons"]=[]
            for extended in (False,True):
                opening,pieces,pad=moving(ws,boxes,hand["margin"],extend=extended)
                anchor=opening_grid(v,opening)
                verdict=analyze(v,pieces,pad,anchor,source,extra,protected,deadline=t+170.)
                end=analyze(v,[(key,x[-1:])for key,x in pieces],pad,{},source,extra,protected,deadline=t+170.)
                row["comparisons"].append(dict(extended=extended,groups=len(pieces),whole=verdict,
                         endpoint=end,max_pad_m=float(max(pad))))
        except (KeyError,ValueError,RuntimeError,ArithmeticError) as exc:
            row["error"]=str(exc)[:130]
    return dict(frame=note["frame"],elapsed_s=monotonic()-t,tests=rows,kinematic_only=True,
          scope="analytic_hull_estimate",current_approval=False,motion_authorized=False,physics_steps=0)
