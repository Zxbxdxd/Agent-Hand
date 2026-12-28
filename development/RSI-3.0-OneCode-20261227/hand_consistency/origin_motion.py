"""Separate an already obstructed ray from newly occluded travel on one signed path.

Checks an optimistic necessary condition at selected robot knots. No camera input,
self attribution, received approval or previously recorded action is changed.
"""
from collections import Counter
from time import monotonic
import numpy as np
from .sealed_sweep import checked
from .columns import opening_grid
from .geometry_projection import vertices,intersect


def classify(view,cloud,anchors):
    counts=Counter()
    by_link={}
    example={}
    for name,hull in cloud:
        hits=intersect(view,hull)
        if hits is None:
            counts['outside']+=1
            continue
        y,x,lo,hi=hits
        stats=Counter()
        z=view.depth[y,x]
        certain=view.own[y,x] & (z==view.own_z[y,x])
        for row,col,a,b,front,known in zip(y,x,lo,hi,z,certain):
            key=int(row*view.depth.shape[1]+col)
            v=max(a,front)
            old=anchors.get(key,())
            valid=any(l<=v+1.e-12 and r>=b-1.e-12 for l,r in old)
            if front<=0:kind='missing'
            elif valid:kind='occupied' if known else 'unassigned_initial'
            else:
                if not old:tag='new'
                elif v<min(q[0]for q in old)-1.e-12:tag='ahead'
                elif b>max(q[1]for q in old)+1.e-12:tag='back'
                else:tag='between'
                kind=('self_' if known else 'external_')+tag
            stats[kind]+=1
            if kind!='occupied' and (kind not in example or example[kind]["span"]<b-v):
                example[kind]=dict(link=name,uv=[int(col),int(row)],optical_z_m=float(front),
                    begin=float(a),end=float(b),span=float(b-v),anchors=old)
        if stats:
            counts+=stats
            if sum(stats.values())!=stats['occupied']:by_link[name]=dict(stats)
    blocked=sum(counts.values())-counts["occupied"]
    return dict(counts=dict(counts),blocked=blocked,outside_opening=blocked-counts["unassigned_initial"],
                details=by_link,example=example)


def run(root,allow,oven):
    screen,d,frame,rec,arrays,request=checked(root,allow,oven)
    ws=screen.p.workspace
    v=ws.visibility
    t=monotonic()
    boxes=arrays['right_hand_1_boxes']
    n=len(boxes)-1
    anchors=opening_grid(v,boxes[0])
    table=[]
    for j in sorted(set([0,1,2,3,6,9,13,17,22,30,n//2,3*n//4,n])):
        if j>n or monotonic()>t+152.:continue
        pieces=[vertices(ws,'right',i,b) for i,b in enumerate(boxes[j])]
        audit=classify(v,pieces,anchors)
        move=np.linalg.norm(boxes[j]-boxes[0],axis=-1)
        table.append(dict(index=j,max_vertex_mm=round(float(move.max()*1000),5),
                    palm_mm=round(float(move[0].max()*1000),5),**audit))
    return dict(scope="sampled original nominal knots; no swept motion certification",
               trajectory_file=rec['file'],frame=frame,total=n,table=table,elapsed_s=monotonic()-t,
               physics_steps=0,robot_output=False,motion_authorized=False,additional_exposures=0)

def toward(root,allow,oven):
    """Score single continuous translations against the *original* opening test.

    A swept outer hull over the full translation (rotation held constant) is
    a sufficient test only. This optimistic kinematic study makes no agent
    calls and never alters the signed depth or anchor identities.
    """
    screen,d,frame,rec,arrays,request=checked(root,allow,oven)
    from .clear_space import in_sensor
    ws=screen.p.workspace
    v=ws.visibility
    t=monotonic()
    boxes=arrays['right_hand_1_boxes'][0]
    anchors=opening_grid(v,boxes)
    local=[vertices(ws,'right',i,b) for i,b in enumerate(boxes)]
    origin=np.array(request["assessed"]["fk"]["right"])
    base=np.array(request["assessed"]["base"])[:3,:3]
    rays=v.sensor[:3,3]-origin[:3,3]
    center=v.sensor[:3,3]-np.vstack([p for n,p in local]).mean(0)
    face=-origin[:3,0]
    along=origin[:3,2]
    table=[]
    for axis,raw in (('stationary',rays),('normal',face),('optical',rays),('middle',center),
                     ('back',face-.19*along),('tip',face+.19*along),('inside',face+.14*origin[:3,1]),
                     ('edge',face-.14*origin[:3,1])):
        direction=raw/np.linalg.norm(raw)
        shift=direction*(.076 if axis!='stationary' else 0.)
        if shift@rays<0:raise ValueError("unexpected camera bearing")
        swept=[(name,np.vstack((p,p+shift))) for name,p in local]
        inside=all(in_sensor(p,v.rgb,v.K,v.shape,v.near,1e-5) and
                   in_sensor(p,v.sensor,v.k,v.depth.shape,v.near,1e-5) for _,p in swept)
        # Measure the full outer hull as well as its translated endpoint.
        # At the next segment the existing hand anchors are no longer available.
        fence=classify(v,swept,anchors)
        terminal=classify(v,[(n,p+shift) for n,p in local],{})
        table.append(dict(axis=axis,body_delta=(base.T@shift).tolist(),inside=inside,
                    front=fence,end_uncovered=terminal["blocked"],end_counts=terminal["counts"]))
    return dict(scope="fixed rotation geometry only; no policy change or approval",frame=frame,
            table=table,elapsed_s=monotonic()-t,physics_steps=0,robot_output=False,
            motion_authorized=False,additional_exposures=0)
