"""Read-only checks for the single-frame target support cost."""
import numpy as np
from .surface_window import window
def run(root,allow,oven):
    from .sensors import bind
    from .optical_fit import measured,penalty
    from rsi_code import disk_budget
    screen,d,frame,*_=bind(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    p=screen.p
    v=p.workspace.visibility
    reg=p.registrations["cup"]
    whole=exposure_objects(p.image.parent,p.workspace,p.registrations)["cup"]["mask"]
    T=reg["world_T_object"]
    bounds=np.asarray(reg["profile"]["bounds"])
    middle=bounds.mean(0)
    rows=[]
    t=np.arange(360)*np.pi/180.
    circle=np.column_stack((np.cos(t),np.sin(t),np.zeros_like(t)))
    rim=middle+circle*(bounds[1]-bounds[0])*.5
    rim[:,2]=middle[2]+.73*(bounds[1,2]-middle[2])
    for limit in (None,.009,.004,.0):
        subset,report=window(v,whole,T,bounds,reserve=.009 if limit is None else limit)
        if limit is None:subset=whole
        if subset.sum()<24:continue
        n,b,info=measured(v,subset,T)
        costs,_=penalty(rim,n,b)
        rows.append(dict(limit=limit,selection=report,points=info["points"],free_rim=int((costs>0).sum()),
                         deficit_2mm=int((costs<-.002).sum()),profile_sha256=info["support_sha256"]))
    return dict(frame=frame,results=rows,scope="cost_diagnostic_only",motion_authorized=False,physics_steps=0)
