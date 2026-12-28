"""Audit sightline to individual pads and the registered object, retaining residuals.

The original actor has no access to this report. No mask or decision changes.
Project only the registered Cup OBJ declared by the solver asset manifest.
"""
from time import monotonic
import numpy as np
from scipy.spatial import ConvexHull
from .sensors import bind
from . import rays
from .fingertips import suggestions
from agent_hand_v2.synthesis import ReachProvider
from agent_hand_v2.review.baseline import SOLVER
from agent_hand_v2.review.solver import scene_for
from agent_hand_v2.common import Budget,pose,check


def solid_parts(points):
    z=np.unique(np.round(points[:,2],7))
    if len(z)!=4:
        raise ValueError("unrecognized cup sections")
    center=(points.min(axis=0)+points.max(axis=0))*.5
    r=np.linalg.norm(points[:,:2]-center[:2],axis=1)
    height=np.round(points[:,2],7)
    rings=sorted(set(np.round(r[height==z[1]],6)))
    check(len(rings)==3,"unbound bottom of lip")
    a=points[(height<z[1])|((height==z[1])&(r<=rings[1]+1.e-7))]
    b=points[(height>z[1])|((height==z[1])&((r<1.e-6)|(r>rings[1]+1.e-7)))]
    return a,b


def material(view,shape,world):
    return [np.unique(np.round(ConvexHull((cloud@world[:3,:3].T+world[:3,3]-
             view.sensor[:3,3])@view.sensor[:3,:3]).equations,12),axis=0) for cloud in shape]


def test(ws,cloud,T,mask,body,by_name):
    view=ws.visibility
    out=[]
    for i,box in enumerate(cloud):
        name,verts=rays.vertices(ws,"right",i,box)
        overlap=rays.intersect(view,verts)
        if overlap is None:out.append(dict(link=name,missing_view=True));continue
        y,x,lo,hi=overlap
        if not len(x):continue
        z=view.depth[y,x]
        is_target=mask[y,x]
        dirs=np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(view.k).T
        near=np.full(len(x),np.inf)
        far=np.full(len(x),-np.inf)
        for eq in body:
            a,b=view._interval(dirs,eq,0.)
            hit=a<=b
            near[hit]=np.minimum(near[hit],a[hit])
            far[hit]=np.maximum(far[hit],b[hit])
        meters=np.linalg.norm(dirs,axis=1)
        valid=near<=far
        offset=(z-near)*meters
        possible=valid&is_target&(abs(offset)<.003)&(hi<far)
        # The signed gap can be positive for fully occluded material.
        out.append(dict(link=name,declared_contact=bool(name in by_name),count=len(x),
                   target=int(is_target.sum()),behind=int((z<lo).sum()),
                   inside_nominal=int((valid&(hi<=far)&(lo>=near)).sum()),
                   nominal_front=int(valid.sum()),agrees_3mm=int(possible.sum()),
                   depth_residual_mm=np.round(np.percentile(offset[valid]*1000,[0,50,100]),3).tolist() if valid.any() else None,
                   max_overrun_mm=round(float(np.max((hi-z)*meters)*1000),4),
                   max_occluded_lead_mm=round(float(np.max((lo-z)*meters)*1000),4),
                   beyond_back=int((valid&(far<hi)).sum())))
    return out


def run(root,allow,oven):
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    from rsi_oven2.entry_geometry import HandCloud
    from rsi_oven2.visibility import exposure_objects
    from rsi_agent_hand.common import frame
    p=screen.p
    ws=p.workspace
    cloud=HandCloud(provider.hands["right"],ws)
    mask=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    obs=d["observation"]
    robot=obs["robot"]
    palm=pose(robot["hands"]["right"]["fk"])
    mount=np.linalg.inv(pose(robot["hands"]["right"]["wrist_fk"]))@palm
    engine=ReachProvider(provider,root/"examples",solver_sha256=SOLVER)
    outputs=[]
    begin=monotonic()
    for spec,req in suggestions(d):
        if spec[3:]!=[1.,-21.]:continue
        scene,q=scene_for(provider,obs,dict(req,intent="grasp",
                 budget=dict(max_candidates=5,iterations=42,starts=12,timeout_ms=10000)),shoulders,allow,oven,patch=d["patch"])
        path=pose(scene.binding["world_T_object"]).copy()
        path[2,3]+=.093
        T=ws._collision_pose(p.registrations['cup'])
        body=material(ws.visibility,solid_parts(scene.surface.vertices),T)
        b=engine.generate(q,scene,Budget(10000),wrist_T_palm=mount.tolist(),upper_m=upper,fore_m=fore,
                   world_object_path=[path.tolist()],scale_m=.002,reserve_m=.003)
        for c in b.get('candidates',[])[:3]:
            engine.verify(c,scene.binding,request=q)
            phases=[]
            for phase in ("pregrasp","grasp","squeeze"):
                tip=c[phase][-1]
                world=scene.world@frame(tip)
                boxes=cloud.points(provider.hands["right"].profile.vector(tip["joints_rad"]))
                data=test(ws,boxes@world[:3,:3].T+world[:3,3],T,mask,body,[z["link"] for z in c["contacts"]])
                phases.append(dict(name=phase,parts=data))
            outputs.append(dict(params=spec,id=c["id"],stages=phases))
    return dict(frame=counts,diagnostic="recorded lens versus declared solids",rows=outputs,
         elapsed_s=monotonic()-begin,robot_output=False,physics_steps=0,motion_authorized=False)
