"""Compare a WAPR registration to independent, uniquely associated native rays in its own shot.

This is not a second pose estimator. No registration, pixel, calibration or
task action is written. Surface residuals are used to compare uncertainty.
"""
import numpy as np
from scipy.ndimage import binary_erosion
from .sensors import bind
from .contact_lens import solid_parts,material
from .shells import unit_rays
from agent_hand_v2.common import check,pose


def summary(data):
    return dict(n=len(data),mm=np.round(np.percentile(np.asarray(data)*1000.,[1,10,50,90,99]),3).tolist() if len(data) else [])


def error(T,shape,view,y,x,rays,z):
    normals=np.zeros_like(rays)
    near=np.full(len(z),np.inf)
    far=np.full(len(z),-np.inf)
    for planes in material(view,shape,T):
        a,b=view._interval(rays,planes,0.)
        visible=(a<=b)&(a<near)
        near[visible]=a[visible]
        far[visible]=b[visible]
        hit=rays[visible]*a[visible,None]
        faces=(hit@planes[:,:3].T+planes[:,3]).argmax(axis=1)
        normals[visible]=planes[faces,:3]
    match=np.isfinite(near)
    dot=np.einsum("ij,ij->i",rays,normals)
    z_hit=rays*z[:,None]
    local=(z_hit@view.sensor[:3,:3].T+view.sensor[:3,3]-T[:3,3])@T[:3,:3]
    facing=match&(dot<-.25)
    xyz=local[facing]
    n=normals[facing]@view.sensor[:3,:3].T@T[:3,:3]
    normal_error=(z[facing]-near[facing])*dot[facing]
    radial=np.linalg.norm(xyz[:,:2],axis=1)
    section=np.clip((xyz[:,2]+.052)/.097,0.,1.)
    side=(np.abs(n[:,2])<.5)&(xyz[:,2]>-.04)&(xyz[:,2]<.044)
    top=(n[:,2]>.96)
    relation=radial-(.028+.006*section)
    splits=[]
    for low,high in ((-.04,-.01),(-.01,.020),(.02,.044)):
        band=side&(xyz[:,2]>=low)&(xyz[:,2]<high)
        splits.append(dict(z=[low,high],surface=summary(relation[band])))
    agreement=abs((z[facing]-near[facing])*np.linalg.norm(rays[facing],axis=1))<.003
    return dict(total=len(x),intersects=int(match.sum()),front=int(facing.sum()),
           optical=summary((z[facing]-near[facing])*np.linalg.norm(rays[facing],axis=1)),
           within_3mm=int(agreement.sum()),normal=summary(normal_error),side=summary(normal_error[side]),
           side_at_height=splits,top=summary(normal_error[top]),top_layer=summary(xyz[top,2]-.054),
           target_normal_agrees_3mm=int((abs(normal_error)<.003).sum()))


def run(root,allow,oven):
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    from rsi_agent_hand.geometry import Surface
    from agent_hand_v2.common import fingerprint
    p=screen.p
    ws=p.workspace
    view=ws.visibility
    cup=p.registrations["cup"]
    labels=exposure_objects(p.image.parent,ws,p.registrations)["cup"]
    mask=labels["mask"]&~view.own&(view.depth>view.near)
    asset=oven/"vision/cup.obj"
    shape=solid_parts(Surface.read(asset,fingerprint(asset)).vertices)
    live=pose(cup["world_T_object"])
    mapped=ws._collision_pose(cup)
    measurements=[]
    all_rays=unit_rays(view.k,view.depth.shape)
    for i in (0,1,2):
        select=mask if not i else binary_erosion(mask,iterations=i)
        y,x=np.nonzero(select)
        if not len(y):continue
        rays=all_rays[y,x]
        z=view.depth[y,x]
        fields=dict(y=y,x=x,rays=rays,z=z)
        measurements.append(dict(erosion=i,registered=error(live,shape,view,**fields),
                            preview=error(mapped,shape,view,**fields)))
    return dict(frame=counts,surface=measurements,registration_score=cup.get("fit_score"),
            reference_origin_in_preview_mm=((live[:3,3]-mapped[:3,3])*1000).tolist(),calibration_qualified=False,
            registration_changed=False,motion_authorized=False,robot_output=False,physics_steps=0)
