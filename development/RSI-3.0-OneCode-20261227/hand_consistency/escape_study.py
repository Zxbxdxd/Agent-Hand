"""Search for measured-opening departures before attempting any new whole-body request.

Deliberately optimistic diagnostic on an immutable recording. No command,
no assumption of authority, no erasure or transfer of the original masks.
"""
from time import monotonic
from copy import copy
import numpy as np
from scipy.spatial.transform import Rotation
from . import rays,columns
from .optical_separation import subtract,separate,restrictions,project
from .sealed_sweep import checked


def blocked(view,box,anchor,margin):
    hit=rays.intersect(view,box,bound=margin)
    if hit is None:return None
    y,x,lo,hi=hit
    if not len(y):return []
    z=view.depth[y,x]
    key=y*view.depth.shape[1]+x
    fail=[]
    for col,row,k,d,l,h in zip(x,y,key,z,lo,hi):
        for a,b in subtract(d,1.8,anchor.get(int(k),[])):
            if min(h,b)-max(l,a)>1.e-9:
                fail.append((int(col),int(row),float(a),float(b),float(min(h,b)-max(l,a))))
    return fail


def conflicts(view,initial,final,anchor,bounds):
    items=[]
    count=0
    total=0.
    for i,(first,second) in enumerate(zip(initial,final)):
        result=blocked(view,np.vstack((first,second)),anchor,float(bounds[i]))
        if result is None:return dict(error="outside_or_degenerate",count=1.e8,items=[])
        if not result:continue
        count+=len(result)
        total+=sum(x[-1]for x in result)
        # Keep both localized and distributed counterexamples in the optimizer.
        # All rays remain in the acceptance re-evaluation above.
        ids=np.argsort([x[-1]for x in result])[::-1]
        if len(ids)>96:ids=np.concatenate((ids[:48],ids[np.linspace(48,len(ids)-1,48,dtype=int)]))
        ixs=np.array(result)[ids]
        direction=np.column_stack((ixs[:,:2],np.ones(len(ixs))))@np.linalg.inv(view.k).T
        items.append((i,direction,ixs[:,2],ixs[:,3]))
    return dict(items=items,count=count,length_mm=total*1000)


def candidate(view,initial,anchor,origin,desired,deadline,*,steps=9):
    goal=np.array(desired,dtype=float)
    A,b=[],[]
    trial=goal.copy()
    rows=[]
    radii=np.array([np.linalg.norm(x-origin,axis=1).max()for x in initial])
    for i in range(steps):
        if monotonic()>deadline:break
        spin=trial[3:]/.1
        final=[(x-origin)@Rotation.from_rotvec(spin).as_matrix().T+origin+trial[:3] for x in initial]
        result=conflicts(view,initial,final,anchor,radii*np.linalg.norm(spin)**2/8.)
        rows.append(dict(count=result['count'],overlap_mm=result.get("length_mm"),twist=trial.tolist(),
                     displacement_mm=float(np.linalg.norm(trial[:3])*1000),
                     angle_deg=float(np.degrees(np.linalg.norm(spin))),iteration=i,error=result.get("error")))
        if result["count"]==0 or not result["items"]:break
        for ix,r,l,h in result["items"]:
            points=initial[ix]
            n,g=separate(points,r,l,h)
            ok=np.isfinite(g)&(g>0.)
            if not np.any(ok):continue
            n,g=n[ok],g[ok]
            # The exact gap is recalculated on the unrounded normals. Merge
            # redundant suggestions only, never the subsequent intersection test.
            x=np.argsort(g)
            keep=x[np.unique(n[x].round(3),axis=0,return_index=True)[1]]
            a,w=restrictions(points,origin,n[keep],g[keep])
            A.append(a);b.append(w*.915)
        updated=project(goal,A,b)
        if np.linalg.norm(updated-trial)<1.e-8:break
        trial=updated
    return rows


def advance(view,initial,anchor,origin,limit,radial=None):
    paths=[]
    targets=((.037,-.062,-.056),(-.057,-.041,-.047),(.0,-.07,-.03),(-.07,.0,-.025))
    if radial:targets=radial
    for goal in targets:
        direction=np.array(goal)
        p=origin.copy()
        pts=list(initial)
        ori=np.eye(3)
        moves=[]
        for _ in range(35 if radial else 18):
            if monotonic()>limit:break
            delta=origin+direction-p
            remaining=float(np.linalg.norm(delta))
            if remaining<1.e-7:break
            wanted=delta*min(.006/remaining,1.)
            hist=candidate(view,pts,anchor,p,np.r_[wanted,[.0,.0,.0]],limit,steps=8)
            if not hist:break
            chosen=hist[-1]
            if chosen["count"]!=0 and radial:
                # Geometric backtracking only. No motion, capture or state reset.
                inc=np.array(chosen["twist"])
                for multiplier in (.62,.38,.18,.08,.035):
                    chosen2=inc*multiplier
                    rotation=Rotation.from_rotvec(chosen2[3:]/.1).as_matrix()
                    changed=[(x-p)@rotation.T+p+chosen2[:3] for x in pts]
                    radii=np.array([np.max(np.linalg.norm(x-p,axis=1)) for x in pts])
                    result=conflicts(view,pts,changed,anchor,radii*np.linalg.norm(chosen2[3:]/.1)**2/8.)
                    if result["count"]==0:
                        chosen=dict(twist=chosen2.tolist(),count=0,displacement_mm=float(np.linalg.norm(chosen2[:3])*1000.))
                        break
            if chosen["count"]!=0:break
            u=np.asarray(chosen["twist"])
            rot=Rotation.from_rotvec(u[3:]/.1).as_matrix()
            pts=[(box-p)@rot.T+p+u[:3] for box in pts]
            p+=u[:3]
            ori=rot@ori
            moves.append(dict(translation_mm=((p-origin)*1000.).tolist(),angle_deg=float(
                     np.degrees(Rotation.from_matrix(ori).magnitude())),delta=chosen,iterations=len(hist)))
            if chosen["displacement_mm"]<.03 or np.linalg.norm(delta)<.0001:break
        paths.append(dict(direction=goal,moves=moves,travel_mm=float(np.linalg.norm(p-origin)*1000.)))
        if monotonic()>limit:break
    return paths


def run(root,allow,oven,*,multi=False,radial=False):
    screen,d,frame,rec,records,query=checked(root,allow,oven)
    ws=screen.p.workspace
    view=ws.visibility
    boxes=records["right_hand_1_boxes"][0]
    H=np.asarray(query["robot"]["hands"]["right"]["fk"])
    origin=(H[:3,3]-view.sensor[:3,3])@view.sensor[:3,:3]
    anchor=columns.opening_grid(view,boxes)
    initial=[]
    for i,x in enumerate(boxes):
        _,p=rays.vertices(ws,"right",i,x)
        initial.append((p-view.sensor[:3,3])@view.sensor[:3,:3])
    v=copy(view);v.sensor=np.eye(4)
    start=monotonic()
    if multi:
        targets=None
        if radial:
            center=np.concatenate(initial).mean(axis=0)
            finger=view.sensor[:3,:3].T@H[:3,2]
            look=view.sensor[:3,:3].T@H[:3,0]
            if look@origin>0:look*=-1
            raw=[-origin,-center,look,look-.42*finger,-center+.12*finger,look+.38*finger]
            targets=[(x*(.07/np.linalg.norm(x))).tolist() for x in raw]
        result=advance(v,initial,anchor,origin,start+159.,targets)
        return dict(frame=frame,paths=result,elapsed_s=monotonic()-start,scope="optimistic_departure_no_updates",
           motion_authorized=False,physics_steps=0)
    track=[]
    for aim in ((.002,-.004,-.006),(-.004,-.003,-.005),(0.,0.,-.007),(.004,.003,-.005),
                (-.005,.003,-.004),(-.008,.0,.0),(.0,-.012,-.005),(.01,-.004,-.008)):
        if monotonic()>start+158.:break
        history=candidate(v,initial,anchor,origin,[*aim,0.,0.,0.],start+165)
        track.append(dict(goal=aim,records=history))
    return dict(frame=frame,methods=track,elapsed_s=monotonic()-start,scope="optimistic_initial_occupancy_only",
              authority=False,physics_steps=0,controller_written=False)


def follow(root,allow,oven):return run(root,allow,oven,multi=True)


def radial(root,allow,oven):return run(root,allow,oven,multi=True,radial=True)
