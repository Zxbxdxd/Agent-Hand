"""Offline sensitivity test for dual-lens occlusion from a single exposure.

Everything below is proposed robot CAD geometry, without a camera call, new
observations, measured pixel reassignment or command. Keep every perturbation
separate. Predicted overlaps can only influence candidate ranking.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from time import monotonic
from .reprojection_risk import forecast
from .view_direction import footprint
from . import shells
from .sealed_sweep import checked


def run(root,allow,oven):
    screen,d,frame,rec,arrays,req=checked(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    p=screen.p
    ws=p.workspace
    v=ws.visibility
    state=req["assessed"]
    H=np.asarray(state["fk"]["right"])
    B=np.asarray(state["base"])[:3,:3]
    skin=[(n,x-H[:3,3],f)for n,x,f in shells.installed(ws) if n.startswith("right_")
          and "elbow"not in n and "wrist"not in n]
    cup=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    pieces=arrays['right_hand_1_boxes'][0]-H[:3,3]
    via=footprint(v,arrays["right_hand_1_boxes"][-1],stride=3)
    end=footprint(v,arrays["right_hand_2_boxes"][-1],stride=3)
    if not (end and via):raise ValueError("unverified endpoint")
    sample=[]
    t=monotonic()
    moves=[(-38,77,24),(-35,85,12),(-30,72,57),(-17,67,64),(-28,92,11),(-25,82,44),
           (-40,73,45),(-43,74,36),(-18,89,20),(-18,92,-11),(-10,91,21),(-7,95,8)]
    for slide in moves:
        for angle in ((-.50,-.12,.25),(-.47,-.085,.235),(-.49,-.12,.065),(-.46,-.04,.15),
                      (-.53,.035,.08),(-.48,-.19,.015),(-.51,-.175,.21),(-.58,-.145,.15),
                      (-.59,-.02,.15),(-.6,.005,.225),(-.60,-.04,.08),(-.44,.035,.245)):
            if monotonic()>t+146.:break
            row=dict(shift=list(slide),orientation=list(angle),scenarios=[])
            for bias,extra in (((0.,0.,0.),(0.,0.,0.)),((3.,-6.,-3.),(.025,-.016,.052)),
                               ((0.,-9.,-3.),(.01,-.05,.085)),((2.,-2.,1.),(-.023,.018,-.02))):
                goal=H[:3,3]+B@(.001*np.add(slide,bias))
                spin=Rotation.from_rotvec(B@np.add(angle,extra)).as_matrix()
                view=footprint(v,pieces@spin.T+goal,stride=3)
                if not view or view[1]<7.:break
                axis=spin@H[:3,0]
                u=v.sensor[:3,3]-goal
                facing=float(-axis@u/np.linalg.norm(u))
                if facing<.88 or -B[:,2]@axis<.75:break
                placed=[(n,x@spin.T+goal,f)for n,x,f in skin]
                _,out=forecast(v,placed,target=cup)
                counts=[int(((grid[0]>0)&(view[0]>0)).sum())for grid in (end,via)]
                row["scenarios"].append(dict(bias_mm=bias,omega=extra,edge_px=view[1],facing=facing,
                     overlaps=counts,**out))
            sample.append(row)
    return dict(scope="posture ranking only; model occlusions are not sensor data",frame=frame,
             estimated=sample,elapsed_s=monotonic()-t,physics_steps=0,additional_exposures=0,
             motion_authorized=False,original_mask_changed=False,robot_output=False)
