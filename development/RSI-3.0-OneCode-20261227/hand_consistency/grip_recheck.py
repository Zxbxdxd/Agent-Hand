"""Compare a signed terminal grip with alternative registered entry poses.

Uses actual closed preflight arrays and the exact immutable candidate. The
same current exposure, offset, original squeeze and hand assignment are fixed.
"""
from copy import deepcopy
import numpy as np
from time import monotonic
from .nominal import solve,traces
from .sealed_sweep import load
from .block_bounds import certify
from .coherent import fit
from .geometry_projection import limits
from . import geometry_projection
from .transport import read
from agent_hand_v2.review.solver import arms
from agent_hand_v2.common import check


def run(root,allow,oven,*,short=False):
    screen,d,note,engine,c,command,evaluate=solve(root,allow,oven)
    from rsi_oven2 import entry_geometry as geom
    from rsi_oven2.palm_geometry import _box_axes,_arc_margin
    from rsi_oven2.visibility import exposure_objects
    from rsi_agent_hand.common import frame
    p=screen.p; ws=p.workspace
    reg=p.registrations["cup"]
    state=screen.robot
    wrist=state["hands"]["right"]
    hand=engine.hands["right"]
    cloud=geom.HandCloud(hand,ws)
    shoulder=arms(dict(robot=state),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))["right"]
    span=c["evidence"]["reach_context"]
    reach=(span["upper_m"],span["fore_m"])
    patch=d["patch"]
    n=np.asarray(patch["normal_object"])
    extent=float(np.max(np.ptp(reg["profile"]["bounds"],axis=0)))
    offset=np.asarray(command[-1]["right"].get("delta_m",[0.,0.,0.]))
    check(len(command)==2 and np.linalg.norm(offset)<=.009 and note["matched_id"],"unexpected request")
    reference,arr=load(allow,d["identity"],note["original_sequence"])
    end=arr['right_hand_2_boxes']
    pad=np.maximum(_arc_margin(end),np.maximum(arr['right_hand_2_pivot'],arr['right_hand_2_fingers']))
    target=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    def project(q):return limits(ws,ws.visibility,q,"right",target)
    def bound(boxes,margin):
        verdict=certify(ws,ws.visibility,"right",boxes,margin,projection=geometry_projection,
                        axis=_box_axes,deadline=monotonic()+6.)
        return {k:v for k,v in verdict.items() if k!="groups"}
    stamp=monotonic()
    squeeze=c["squeeze"][-1]
    closing=cloud.points(hand.profile.vector(squeeze["joints_rad"]))
    T=np.array(reg["world_T_object"])@frame(squeeze)
    final=closing@T[:3,:3].T+T[:3,3]+offset
    check(end[-1].shape==final.shape,"link geometry")
    frozen=dict(file=reference["file"],candidate=c["id"],call=note["original_sequence"],offset_m=offset.tolist(),
       original_issues=reference["issues"],nominal_end=project(final),actual_preflight_end=project(end[-1]),
       actual_preflight_start=project(end[0]),max_corner_error_mm=float(1000*np.max(np.linalg.norm(final-end[-1],axis=-1))),
       sweep=bound(end,pad))
    rows=[]
    motion=[]
    traces(screen,motion)
    seeds=[(.65,-.9,.15),(.5,.5,0.),(.5,.95,-.1),(1.,-.2,-.25),(.85,.65,.15),
             (.7,-.2,.18),(.48,-.46,-.16),(.3,.22,.12),(.8,-.68,-.08),(.24,-.84,.28)]
    if short:seeds=[(x,y,z)for x in (.012,.035,.055) for y,z in ((0.,.25),(-.025,.18),(.025,.18),(0.,0.),(.03,.5),(-.03,.5))]
    for rise,lateral,turn in seeds:
        if monotonic()>stamp+153:break
        sample=dict(seed=[rise,lateral,turn],permission=False)
        rows.append(sample)
        t=monotonic()
        try:
            seed=geom.entry_seed(c,dict(rise=rise,lateral=lateral,turn=turn),n,extent)
            fitter=fit
            if short:
                from . import compact_entry
                seed=compact_entry.start(c,reg,n,ws.visibility.sensor[:3,3],(rise,lateral,turn))
                fitter=compact_entry.fit
            pose=fitter(geom.search,c,reg,hand,wrist,patch,np.asarray(shoulder),reach,
                  monotonic()+3.,cloud,ws._collision_pose(reg),seed,offset)
            sample["search_ms"]=1000*(monotonic()-t)
            if not pose:
                sample["error"]="no_entry";continue
            trial=deepcopy(command)
            trial[0]["seconds"]=1.36
            trial[0]["right"].update(xyz=pose["xyz"],xyzw=pose["xyzw"],express="world",delta_m=offset.tolist())
            motion.clear()
            out=evaluate(trial)
            path=next(s for s in motion if s["side"]=="right" and s["segment"]==2 and s["link"]=="hand")
            proof=bound(path["boxes"],path["margin"])
            sample.update(issues=out["issues"],hits=out["hits"],closure=proof,
                     simulated_acceptance=None,estimated_feasible=out["feasible"],
                     end_error_mm=float(1000*np.max(np.linalg.norm(path["boxes"][-1]-end[-1],axis=-1))))
        except (ValueError,RuntimeError,KeyError,IndexError,ArithmeticError) as exc:
            sample["error"]=str(exc)[:175]
    return dict(frame=note["frame"],recorded=frozen,variants=rows,
              planner_recomputed=True,physics_steps=0,robot_output=False,
              motion_authorized=False,elapsed_s=monotonic()-stamp)

def shorter(root,allow,oven):
    return run(root,allow,oven,short=True)
