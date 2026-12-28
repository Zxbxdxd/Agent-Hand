"""Offline test of full paths with one explicit, non-contact intermediate waypoint.

Neither the withdrawal in isolation nor a visibility study authorizes the
combined action. All variants use the unmodified full reach classification.
"""
from copy import deepcopy
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation as R
from .nominal import solve,traces
from . import columns,rays
from .aperture import BlockedVolume


def run(root,allow,oven):
    screen,data,note,engine,candidate,action,evaluate=solve(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    p=screen.p
    ws=p.workspace
    view=ws.visibility
    robot=screen.robot
    B=np.asarray(robot["base_T"])
    right=np.asarray(robot["hands"]["right"]["fk"])
    shift=[(-.025,.04,.015),(-.038,.042,.035),(-.050,.023,.038),(-.036,.02,.056),
           (-.035,.048,-.002),(-.025,.057,.023),(-.021,.038,.067),(-.052,.018,.020),
           (-.028,-.012,.045),(-.053,-.021,.055),(-.051,.017,-.022),(-.040,.03,.002)]
    area=[]
    traces(screen,area)
    result=[]
    start=monotonic()
    mask=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    own,more=rays.shell_support(screen,data)
    for spec in [None,*shift]:
        if monotonic()>start+162.:break
        steps=deepcopy(action)
        if spec is not None:
            d=B[:3,:3]@np.asarray(spec)
            steps.insert(0,dict(seconds=.72,right=dict(use_measured=True,express="world",delta_m=d.tolist())))
        summary=dict(waypoint=spec)
        result.append(summary)
        area.clear()
        try:
            full=evaluate(steps)
        except (ValueError,RuntimeError) as err:
            summary.update(error=str(err))
            continue
        summary.update(issues=full["issues"],hits=full["hits"],visibility=full["gaps"],
            body_gap=full["clearance_mm"],wrist=full["wrist_mm"],tilt_margin=full["tilt_margin_deg"])
        groups=[s for s in area if s["side"]=="right" and s["link"]=="hand"]
        anchor=columns.opening_grid(view,groups[0]["boxes"][0])
        motions=[]
        for child in groups[:-1]:
            boxes=child["boxes"]
            initial=child["segment"]==1
            totals=[]
            for j in np.unique(np.linspace(0,len(boxes)-1,9,dtype=int)):
                stats=columns.coverage(ws,"right",boxes[j],anchor if initial else {},(own,more,mask))
                a=stats["totals"]
                totals.append([int(j),a.get("new_self",a.get("self_new",0)),a.get("unidentified_new",0),
                             a.get("target_new",0),a.get("outside",0)])
            motions.append(totals)
        summary.update(motion=motions)
    return dict(note,alternatives=result,labels=["index","new_self","other_new","target","outside"],
                        wall_s=monotonic()-start,visibility_changed=False,physical_actions=0)
