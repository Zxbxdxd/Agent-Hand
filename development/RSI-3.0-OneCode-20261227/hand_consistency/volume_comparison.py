"""Determine whether a protected palm housing also occludes the thumb roots.

Offline necessary conditions only. Model-based shadow and visibility tests
on a frozen recording are never used to authorize a motion.
"""
from collections import Counter
from time import monotonic
import numpy as np
from scipy.spatial import ConvexHull
from . import columns,rays
from .sealed_sweep import checked
from .gap_types import analysis


def installed(ws,boxes):
    from rsi_oven2.palm_geometry import _SIGNS,_box_axes
    m=ws.ik.m
    pieces=[]
    for i,b in enumerate(boxes):
        slot=ws.groups["right","hand"][i]
        g=ws.geom_ids[slot]
        body=m.geom_bodyid[g]
        name=m.body(int(body)).name.split("/")[-1]
        mesh_axes=_box_axes(b[None])[0][0]
        from scipy.spatial.transform import Rotation as Rot
        basis=Rot.from_quat(np.roll(m.geom_quat[g],-1)).as_matrix()
        R=mesh_axes@basis.T
        t=b.mean(0)-R@(m.geom_pos[g]+basis@m.geom_aabb[g,:3])
        for key,pos,rot,box,mesh in ws.shells:
            if key!=body:continue
            vertices=(m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]]@rot.T+pos)@R.T+t
            volume=ConvexHull(vertices)
            bounds=((box[:3]+_SIGNS*box[3:])@rot.T+pos)@R.T+t
            pieces.append((name,vertices[volume.vertices],bounds))
    return pieces


def run(root,allow,oven):
    screen,d,counts,rec,arrays,request=checked(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    ws=screen.p.workspace
    v=ws.visibility
    p=screen.p
    labels=exposure_objects(p.image.parent,ws,p.registrations)
    occupied=np.zeros_like(v.depth,bool)
    for item in labels.values():occupied |= item["mask"]
    source,extra=rays.shell_support(screen,d)
    H=np.asarray(request["assessed"]["fk"]["right"])
    direction=H[:3,0].copy()
    if direction@(v.sensor[:3,3]-H[:3,3])<0:direction*=-1
    boxes=arrays["right_hand_1_boxes"][0]
    initial=[rays.vertices(ws,"right",j,b) for j,b in enumerate(boxes)]
    shells=installed(ws,boxes)
    leftout=sorted(set(k for k,_ in initial)-set(k for k,_,_ in shells))
    t=monotonic()
    rows=[]
    for mode in ("contact","housing","all"):
        additions=[x for x in shells if mode=="all" or mode=="housing" and "hand_base" in x[0]]
        complete=initial+[(n+"_shell",x)for n,x,b in additions]
        baseline=np.concatenate((boxes,np.stack([b for n,x,b in additions]))) if additions else boxes
        anchors=columns.opening_grid(v,baseline)
        for mm in (0,4,31,77):
            if monotonic()-t>163:break
            sample=analysis(ws,v,complete,mm*.001*direction,anchors,source,extra,occupied)
            rows.append(dict(mode=mode,mm=mm,body_count=len(complete),**sample))
    return dict(scope="compare_only_added_body_on_both_sides",measured_normals=direction.tolist(),frame=counts,
          trial=rows,topology_unknown=True,not_available=leftout,elapsed_s=monotonic()-t,
          motion_authorized=False,physics_steps=0,robot_output=False)
