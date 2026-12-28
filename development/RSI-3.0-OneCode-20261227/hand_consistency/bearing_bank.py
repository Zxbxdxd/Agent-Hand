"""Single-exposure ranking experiment for a post-adjustment optical contour.

Scores use calibrated imager geometry and installed robot CAD. They do not
generate any sensor input. No object pose is carried across a movement.
"""
from time import monotonic
from itertools import product
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from .reprojection_risk import forecast
from .sealed_sweep import checked
from . import shells
from .view_direction import footprint


def run(root,allow,oven):
    screen,d,frame,rec,arrays,request=checked(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    p=screen.p
    ws=p.workspace
    v=ws.visibility
    H=np.array(request["assessed"]["fk"]["right"])
    base=np.array(request["assessed"]["base"])
    axis=base[:3,:3]
    visible=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    pad=arrays["right_hand_1_boxes"][0]
    normal=H[:3,0]
    closing=arrays["right_hand_2_boxes"][-1]
    mask=footprint(v,closing,stride=3)
    elements=[(s,x-H[:3,3],f)for s,x,f in shells.installed(ws)
            if s.startswith("right_") and "wrist"not in s and "elbow" not in s]
    t=monotonic()
    rows=[]
    moves=((-40,89,5),(-38,77,24),(-28,92,11),(-42,69,34),(-46,79,21),(-50,78,0))
    trials=product(moves,(-.47,-.53,-.6,-.67),(-.14,-.085,-.04,.035),(.08,.16,.235))
    checked_count=0
    for delta,roll,pitch,yaw in trials:
        if monotonic()>t+147:break
        u=(axis@delta)*.001
        omega=axis@[roll,pitch,yaw]
        R=Rotation.from_rotvec(omega).as_matrix()
        h=H[:3,3]+u
        end=(pad-H[:3,3])@R.T+h
        screen_end=footprint(v,end,stride=3)
        if not screen_end or screen_end[1]<5.:continue
        group=[(name,x@R.T+h,face) for name,x,face in elements]
        hidden,s=forecast(v,group,target=visible)
        checked_count+=1
        cup=s["target_overlap"]
        overlay=int(np.sum((mask[0]>0)&(screen_end[0]>0))) if mask else None
        bearing=v.sensor[:3,3]-h
        facing=float(-R@normal@bearing/np.linalg.norm(bearing))
        if overlay is None:continue
        rows.append(dict(competing=s["self_occlusion"],grazing=s["grazing_01"],
            contact=overlay,cup=cup,pixels=s["visible_hand"],edge=screen_end[1],
            orientation=facing,inc=delta,angle=[roll,pitch,yaw]))
    return dict(frame=frame,elapsed_s=monotonic()-t,rows=rows,n=checked_count,scope="nominal_wrist_only",
             glare_or_occlusion_not_excluded=True,motion_authorized=False,physics_steps=0,new_frames=0)
