"""Exact single-shutter first-surface trace for otherwise unassigned opening rays.

No mask changes and no transfer of depth data between exposures. This
forensic split includes both ignored native bearings and RGB winners.
"""
from time import monotonic
from collections import Counter
import numpy as np
from .sealed_sweep import checked
from .rays import vertices,intersect,shell_support
from .volume_comparison import installed


def run(root,allow,oven):
    screen,d,counts,rec,arrays,request=checked(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    p=screen.p
    ws=p.workspace
    v=ws.visibility
    source,extra=shell_support(screen,d)
    labels=exposure_objects(p.image.parent,ws,p.registrations)
    boxes=arrays["right_hand_1_boxes"][0]
    hand=[vertices(ws,"right",i,b) for i,b in enumerate(boxes)]
    parts=[(name+"/surface",points) for name,points,_ in installed(ws,boxes)]
    t=monotonic()
    todo={}
    unknown=0
    for name,points in hand+parts:
        hit=intersect(v,points,bound=1.e-5)
        if hit is None:
            unknown+=1
            continue
        y,x,lo,hi=hit
        keep=~source[y,x]
        for u,w,a,b in zip(x[keep],y[keep],lo[keep],hi[keep]):
            item=todo.setdefault((int(u),int(w)),dict(intervals=[]))
            item["intervals"].append(dict(link=name,near=a,far=b))
    rays=[]
    types=Counter()
    for (u,w),item in todo.items():
        if monotonic()-t>39:break
        distance=v.depth[w,u]
        ray=np.linalg.inv(v.k)@[u,w,1.]
        final=v.sensor[:3,:3]@ray
        scan=ws.exposure_shells.witness(ws.frame,[u,w],v.sensor[:3,3],final,distance,v.near,.95) or {}
        named=[key for key,entry in labels.items()if entry["mask"][w,u]]
        core=any(not q["link"].endswith("/surface") for q in item["intervals"])
        center=scan.get("front_face") and abs(scan.get("return_minus_surface_mm",99.))<3.
        supported=bool(not named and center and extra[w,u] and not ws.registered_native[w,u]
                   and scan.get("nearest_link","").startswith("right_") and distance>v.near)
        row=dict(item,pixel=[u,w],original_contact_geometry=core,assigned_in_original=False,objects=named,
                  native_only=not bool(ws.registered_native[w,u]),shell_match=bool(extra[w,u]),
                  exact_first=scan,center_and_distance=supported,depth=distance,
                  patch_m=v.depth[max(0,w-2):w+3,max(0,u-2):u+3].round(6).tolist(),
                  assigned_patch=source[max(0,w-2):w+3,max(0,u-2):u+3].astype(int).tolist())
        rays.append(row)
        types[("core_" if core else "shell_")+("corroborated" if supported else "unresolved")]+=1
    return dict(frame=counts,scope="inspect_only",unassigned=len(todo),recorded=len(rays),unsupported=unknown,
            rays=rays,groups=dict(types),elapsed_s=monotonic()-t,has_added_masks=False,
            physics_steps=0,robot_output=False,motion_authorized=False)
