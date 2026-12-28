"""Risk-only ordering of OneCode's declared empty references.

Every proposal needs an explicit fresh whole-body preview. No raw clearance,
visibility, candidate, contact, stabilization or timing verdict is overwritten.
"""
from __future__ import annotations
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation


def footprint(view,points,*,stride=4):
    grids=[]
    for lens,k,shape in ((view.rgb,view.K,view.shape),(view.sensor,view.k,view.depth.shape)):
        a=(points-lens[:3,3])@lens[:3,:3]
        if not np.isfinite(a).all() or a[:,:,2].min()<=view.near:return None
        projected=a@k.T
        uv=projected[:,:,:2]/projected[:,:,2,None]
        lo=uv.min(1)
        hi=uv.max(1)
        edge=float(np.minimum(lo,np.array(shape[::-1])-1-hi).min())
        if edge<=.5:return None
        grids.append((edge,lo,hi))
    edge,lo,hi=grids[1]
    # Deliberately loose boxes are fast for screening. No point, positive
    # label or collision exemption is derived from these projected corners.
    occ=np.zeros(view.depth[::stride,::stride].shape,np.int16)
    for (x,y),(u,v) in zip(np.floor(lo/stride).astype(int),np.ceil(hi/stride).astype(int)):
        occ[y:v+1,x:u+1]+=1
    return occ,min(edge,grids[0][0])


def risk(ws,arrays):
    # Propagate wrist-attached geometry only as a risk cue. The real IK
    # recomputes articulation. Always distinguish sampled and continuous tests.
    from rsi_oven2.palm_geometry import _box_axes
    boxes=arrays.reshape(-1,8,3)
    center=boxes.mean(1)
    radius=np.linalg.norm(boxes-center[:,None],axis=2).max(1)+.003
    rows=ws.tree.query_ball_point(center,radius)
    nonempty=[k for k,row in enumerate(rows)if row]
    if not nonempty:return 0,0
    subset=[rows[k] for k in nonempty]
    ids=np.repeat(nonempty,[len(r) for r in subset])
    points=ws.tree.data[np.concatenate(subset).astype(int)]
    axes=_box_axes(boxes)[0]
    half=abs((boxes[:,0]-center)[:,None,:]@axes)[:,0]
    delta=np.einsum("ij,ijk->ik",points-center[ids],axes[ids])
    score=np.max(abs(delta)-half[ids],axis=1)
    return int(np.count_nonzero(score<0)),int(np.count_nonzero(score<=.003))


def compare(ws,current,base,palm,entry,contact,menu,*,deadline):
    view=ws.visibility
    hand=ws.groups["right","hand"]
    arm=ws.groups["right","forearm"]
    end=footprint(view,contact[hand])
    via=footprint(view,entry[hand])
    if end is None or via is None:return []
    home=palm[:3,3]
    origin=(base[:3,:3].T@(home-base[:3,3]))
    relative=current[np.r_[hand,arm]]-home
    rows=[]
    for i,params in enumerate(menu):
        if monotonic()>=deadline:break
        v=base[:3,:3]@np.asarray(params[:3],float)
        omega=base[:3,:3]@np.asarray(params[3:],float)
        p=origin+np.asarray(params[:3])
        if (not .088<=np.linalg.norm(v)<=.109 or p[0]<.081 or not -.195<p[1]<=-.064 or p[2]>.263):continue
        t=np.linspace(0.,1.,13)
        r=Rotation.from_rotvec(t[:,None]*omega).as_matrix()
        cloud=np.einsum("ijk,abk->iabj",r,relative)+(home+t[:,None]*v)[:,None,None,:]
        actual=footprint(view,cloud[-1,:len(hand)])
        if actual is None:continue
        grid,margin=actual
        upper=int(((end[0]>0)&(grid>0)).sum())
        prep=int(((via[0]>0)&(grid>0)).sum())
        self_overlay=int(np.maximum(0,grid-1).sum())
        palm_axis=r[-1]@palm[:3,0]
        bearing=view.sensor[:3,3]-home-v
        cosine=float(-palm_axis@bearing/np.linalg.norm(bearing))
        deep,near=risk(ws,cloud[1:])
        cost=100*deep+5*near+3*upper+prep+.06*self_overlay+max(0.,15.-margin)-22*cosine
        if np.isfinite(cost):
            rows.append(dict(index=i,rank=float(cost),target_overlap=upper,entry_overlap=prep,
                     nominal_edge_px=margin,orientation=cosine,sampled_overlap=deep,sampled_near=near))
    return sorted(rows,key=lambda d:(d["rank"],d["index"]))


def suggestion(ws,host,rows,parts,bindings,assessment,current,menu):
    if (not menu or not ws.frame or ws.frame!=host.frame or ws.visibility is None or ws.visibility.error
        or host.latest["stale"] is not False or host.latest.get("calibration")!="current"
        or not ws.tree.n or not len(rows) or len(bindings)!=len(rows)):return None
    info=assessment.get("environment",{})
    if (info.get("checked") is not True or info.get("stale") is not False or assessment.get("feasible")
            or "view_coverage_insufficient" not in assessment["issues"]):return None
    key=rows[-1].get("right",{}).get("candidate")
    ref=bindings[-1].get("right",{})
    if (not key or ref.get("candidate")!=key or ref.get("frame_id")!=ws.frame or ref.get("object_id")!="cup"
            or not current or ref.get("pose_source")!="current" or ref.get("calibration")!="current"):return None
    t=monotonic()
    measured,via,end,base,palm=current
    ranking=compare(ws,measured,np.asarray(base),np.asarray(palm),via,end,menu,deadline=t+.48)
    from .free_sweep_rank import attach
    ranking=attach(ws,measured,base,palm,menu,ranking,t+.48)
    return dict(schema="empty-reference-rank/1",side="right",candidate=key,frame_id=ws.frame,
                instance_id=ref.get("instance_id"),object_id="cup",observation_id=ref.get("observation_id"),role="free",motion_authorized=False,
                full_preview_required=True,table=menu,sorted=ranking,computed_ms=1000*(monotonic()-t))
