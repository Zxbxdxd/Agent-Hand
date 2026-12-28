"""Offline geometric ordering of real, finite changes of a measured empty hand.

Only silhouettes of the installed collision model are predicted. A proposed
future field of view is never trusted as a new measured exposure.
"""
from __future__ import annotations
from time import monotonic
import itertools
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from scipy.spatial.transform import Rotation as R

from .sealed_sweep import checked


def shadow(boxes,view,*,step=3):
    # Rasterize the enclosing polygons solely to rank an empty-hand maneuver.
    images=[]
    for camera,k,shape in ((view.rgb,view.K,view.shape),(view.sensor,view.k,view.depth.shape)):
        rays=(boxes-camera[:3,3])@camera[:3,:3]
        if rays[...,2].min()<view.near:return None
        pix=rays@k.T
        uv=pix[:,:,:2]/pix[:,:,2,None]
        room=float(np.minimum(uv.min((0,1)),np.array(shape[::-1])-1-uv.max((0,1))).min())
        if room<1.:return None
        images.append((uv,room))
    uv,edge=images[-1]
    grid=np.zeros(view.depth[::step,::step].shape,np.int16)
    for poly in uv/step:
        a=np.maximum(np.floor(poly.min(0)).astype(int),0)
        b=np.minimum(np.ceil(poly.max(0)).astype(int)+1,np.array(grid.shape[::-1]))
        x,y=a
        u,v=b
        try:
            lines=ConvexHull(poly).equations
        except QhullError:return None
        j,i=np.mgrid[y:v,x:u].reshape(2,-1)
        inside=np.ones(len(i),bool)
        for A,B,C in lines:
            inside&=(i*A+j*B+C<=1.e-10)
        grid[j[inside],i[inside]]+=1
    return grid,edge,images[0][1]


def run(root,allow,oven,*,away=False):
    screen,data,counts,rec,arrays,request=checked(root,allow,oven)
    ws=screen.p.workspace
    view=ws.visibility
    raw=arrays["right_hand_1_boxes"][0]
    goal=arrays["right_hand_2_boxes"][-1]
    pre=arrays["right_hand_1_boxes"][-1]
    robot=request["robot"]
    palm=np.asarray(robot["hands"]["right"]["fk"])
    local=(raw-palm[:3,3])@palm[:3,:3]
    base=np.asarray(robot["base_T"])
    initial=np.linalg.inv(base)@palm
    step=3
    def mask(g):
        x=shadow(g,view,step=step)
        if x is None:raise ValueError("archive terminal not in view")
        return x[0]>0
    final=mask(goal)
    entry=mask(pre)
    def score(shift,angle,motion):
        transformed=initial.copy()
        transformed[:3,3]+=shift
        transformed[:3,:3]=R.from_rotvec(motion).as_matrix()@transformed[:3,:3]@R.from_rotvec([0.,0.,angle]).as_matrix()
        x=base@transformed
        world=local@x[:3,:3].T+x[:3,3]
        test=shadow(world,view,step=step)
        if test is None:return None
        grid,margin,rgb=test
        overlap=(grid>0)
        area=int(overlap.sum())
        value=float(np.sum(np.maximum(0,grid-1))/max(1,area))
        cosine=float(x[:3,0]@(view.sensor[:3,3]-x[:3,3])/np.linalg.norm(view.sensor[:3,3]-x[:3,3]))
        return dict(displacement=shift,angle=angle,turn=motion,depth_margin=margin,rgb_margin=rgb,
                 self_overlap=value,silhouette_bins=area,palm_to_lens_cosine=cosine,
                 intersection_end=int((overlap&final).sum()),intersection_pre=int((overlap&entry).sum()))
    before=score([0.,0.,0.],0.,[0.,0.,0.])
    best=[]
    n=0
    t=monotonic()
    proposals=itertools.product((-.082,-.064,-.038,-.016,.0),(-.05,-.025,0.,.03,.055,.081,.10),
                                         (-.03,.01,.035,.055,.079,.096),(.0,.20,.4,.62,.84))
    if away:
        proposals=itertools.product((-.063,-.04,-.027,-.014,.0,.02),(.005,.016,.035,.052,.073,.089),
                       (.005,.024,.045,.061,.072,.08,.092),(-.24,-.43,-.59,-.72,-.88))
    for dx,dy,dz,roll in proposals:
        displacement=[dx,dy,dz]
        n+=1
        end=initial[:3,3]+displacement
        if (not .087<=np.linalg.norm(displacement)<=.12 or not .07<=end[0] or not -.25<end[1]<-.065
                or not .078<end[2]<.26):continue
        a=score(displacement,0.,[float(roll),-.04,.08]) if away else score(
                    displacement,roll,[0.,-.05,float(np.clip(dy/.4,-.18,.18))])
        if a is not None:
            a["cost"]=2*a["intersection_end"]+a["intersection_pre"]+100*a["self_overlap"]-20*a["palm_to_lens_cosine"]+max(0.,12.-a["depth_margin"])
            if away:
                a["cost"]=a["intersection_end"]*2+a["intersection_pre"]+40*a["self_overlap"]+50*a["palm_to_lens_cosine"]+max(0.,24.-a["depth_margin"])
            best.append(a)
    best.sort(key=lambda q:q["cost"])
    if away:
        from agent_hand_v2.review.recorded_scene import assess
        from agent_hand_v2.review.solver import arms
        from agent_hand_v2.common import rigid
        from .transport import read
        from rsi_agent_hand.provider import AgentHand
        provider=AgentHand(allow/"hands",root/"free")
        arm=arms(dict(robot=robot),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))
        c=read(root/"robot-only.json")
        lengths={o["name"].split("/")[-1]:float(np.linalg.norm(o["pos"])) for o in c["bodies"] if "parent" in o}
        length=lambda names:sum(lengths["right_"+k+"_link"] for k in names)
        upper=length(("shoulder_roll","shoulder_yaw","elbow"))
        fore=length(("wrist_roll","wrist_pitch","wrist_yaw"))
        left=request["idle_left"]
        anchors=dict(left=rigid(left["xyz"],left["xyzw"]),right=palm)
        screen.robot=robot
        for item in best[:28]:
            if monotonic()-t>158:break
            rot=base[:3,:3]@item["turn"]
            dx=base[:3,:3]@item["displacement"]
            plan=[dict(seconds=1.58,settle_s=.36,right=dict(use_measured=True,express="world",
                                                         delta_m=dx.tolist(),rotvec=rot.tolist()))]
            try:
                out=assess(screen,plan,provider,None,arm,upper,fore,origins=anchors)
                item["preview"]={k:out[k] for k in ("feasible","issues","motion_type","wrist_mm","tilt_margin_deg")}
            except (ValueError,RuntimeError) as exc:
                item["preview"]=dict(feasible=False,error=str(exc))
    return dict(frame=counts,initial=before,proposals=n,inside=len(best),top=best[:28],elapsed_s=monotonic()-t,
           scope="frozen_camera_silhouette_forecast_only",motion_authorized=False,physics_steps=0)


def away(root,allow,oven):return run(root,allow,oven,away=True)
