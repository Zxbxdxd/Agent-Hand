"""Check uncertain articulated forearm samples by a second separating direction.

Uses only the very same signed body vertices and measured points. A
nearer physical mesh or any unresolved enclosure always remains a blocker.
"""
import numpy as np
from time import monotonic
from . import distance
from .sealed_sweep import checked


def evaluate(ws,geom,side,index,ends,point):
    ix=ws.groups[side,"forearm"][index]
    model=ws.ik.m
    g=int(ws.geom_ids[ix])
    if ws.primitives[ws.links[ix]] or model.geom_type[g]!=7:return None
    mesh=int(model.geom_dataid[g])
    if mesh<0:return None
    a=int(model.mesh_vertadr[mesh])
    xyz=model.mesh_vert[a:a+model.mesh_vertnum[mesh]].astype(float)
    basis=geom._box_axes(ends)[0]
    world=(xyz-model.geom_aabb[g,:3])@basis.swapaxes(1,2)+ends.mean(1)[:,None]
    if not np.isfinite(world).all() or not np.allclose(np.linalg.det(basis),1.,atol=1.e-7):return None
    both=distance.interval(world.reshape(-1,3),point[None])
    if not both:return None
    return dict(lower_mm=1000*both["bound_m"],upper_mm=1000*both["upper_m"],
           collision=bool(model.geom_contype[g] or model.geom_conaffinity[g]),
           geom=g,link=model.body(int(model.geom_bodyid[g])).name,vertices=len(xyz))


def run(root,allow,oven):
    screen,d,counts,rec,arrays,request=checked(root,allow,oven)
    from rsi_oven2 import palm_geometry as g
    from rsi_oven2.forearm_witness import joint_bow
    ws=screen.p.workspace
    t=monotonic()
    result=[]
    indices=arrays["robot_indices"]
    screen.robot=request["robot"]
    time0=screen.body()
    for side in ("left","right"):
        boxes=arrays[side+"_forearm_1_boxes"]
        knots=np.repeat(time0[None],len(boxes),axis=0)
        knots[1:,indices]=arrays["arm_1"]
        bow=joint_bow(ws,side,knots)
        margin=np.maximum(np.maximum(g._arc_margin(boxes),arrays[side+"_forearm_1_pivot"]),bow)
        seen=set()
        for step in range(len(boxes)-1):
            if monotonic()-t>78:break
            for j in range(boxes.shape[1]):
                if j in seen:continue
                ends=boxes[step:step+2,j]
                center=ends.reshape(-1,3).mean(0)
                pad=margin[step,j]+.0030101
                xyz=ws.tree.data[ws.tree.query_ball_point(center,
                     np.linalg.norm(ends.reshape(-1,3)-center,axis=1).max()+pad)]
                if not len(xyz):continue
                for u in xyz[g._axis_gap(ends,xyz)<=pad]:
                    original=ws._mesh_gap(side,"forearm",j,ends,u)
                    if original>pad:continue
                    exact=evaluate(ws,g,side,j,ends,u)
                    result.append(dict(side=side,interval=step,box=j,sample=u.tolist(),
                       needed_mm=float(pad*1000.),prior_mm=1000.*float(original) if np.isfinite(original) else None,
                       recalculation=exact))
                    seen.add(j)
                    break
    return dict(frame=counts,intervals="first unresolved only for each forearm body",probe=result,
            elapsed_s=monotonic()-t,physics_steps=0,robot_output=False,motion_authorized=False)
