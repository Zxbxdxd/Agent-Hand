"""Offline analysis of an independently previewed withdrawal and a full multi-part request.

Do not grant motion from the separated checks. Report the full, original
decision verbatim. Every unverified part, timeout or changed reference is
a counterexample. This module is never staged with the actuator worker.
"""
from time import monotonic
from copy import deepcopy
from collections import Counter
import numpy as np

from .nominal import solve,traces
from .coherent import fit
from .support_offset import proposal
from .block_bounds import certify
from . import geometry_projection as projection
from .transport import read
from agent_hand_v2.review.solver import arms
from .sweep_review_inputs import digest_arrays


def run(root,allow,oven,*,verify=False,verify_extra=False):
    screen,d,note,engine,c,original,evaluate=solve(root,allow,oven)
    from rsi_oven2 import entry_geometry as geom
    from rsi_oven2.palm_geometry import _box_axes
    p=screen.p
    ws=p.workspace
    reg=p.registrations["cup"]
    state=screen.robot
    base=np.asarray(state["base_T"])
    wrist=state["hands"]["right"]
    shoulder=arms(dict(robot=state),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))["right"]
    span=c["evidence"]["reach_context"]
    limit=(span["upper_m"],span["fore_m"])
    joint=engine.hands["right"]
    hand=geom.HandCloud(joint,ws)
    patch=d["patch"]
    normal=np.asarray(patch["normal_object"])
    extent=float(np.max(np.ptp(reg["profile"]["bounds"],axis=0)))
    trajectory=[]
    traces(screen,trajectory)
    begin=monotonic()
    samples=[]
    from .precheck import sha
    from .sweep_review import robot_indices
    joint_selection=robot_indices(ws.ik.m,ws.ik.root)
    checkpoint={}
    planner=screen.planner.plan
    def check_reference(*arg,**kw):
        parts=planner(*arg,**kw)
        first=parts[0]
        joint_knots=np.stack(first[-1]["_arm_knots"])[:,joint_selection]
        checkpoint.clear()
        checkpoint.update(times=sha(first[0]),start_hand=sha(first[1]),end_hand=sha(first[2]),
                     goals=sha(first[3]),candidate=sha(first[4]),palms=sha(first[5]),trunk=sha(first[6]),
                     robot_cad_joints=sha(joint_knots),knots=len(joint_knots),duration=first[-1]["duration"])
        return parts
    screen.planner.plan=check_reference
    def check_hull(row):
        return certify(ws,ws.visibility,"right",row["boxes"],row["margin"],
                     projection=projection,axis=_box_axes,deadline=min(begin+187,monotonic()+12.))
    def signature(rows):
        return digest_arrays([x[k] for x in rows if x["segment"]==1 for k in ("boxes","margin")])
    headings=[(-.021,.038,.067),(-.036,.051,.045),(-.022,.057,.049),(-.025,.057,.023),
              (-.029,.048,.063),(-.015,.064,.039)]
    for fraction in (.6,1.,.3):
        if monotonic()>begin+160:break
        hint=proposal(reg,patch,ws.visibility.sensor[:3,3],limit=.009,reserve_fraction=fraction)
        if not hint:continue
        gap=hint["delta_m"]
        variants=((.65,-.9,.15),(.50,.5,0.),(.5,.95,-.1),(1.,-.2,-.25))
        for a,b,t in variants:
            if verify_extra and not (fraction==1. and (a,b,t)==(.5,.5,0.)):continue
            if verify and (fraction==1. or (a,b,t) not in ((.50,.5,0.),(.5,.95,-.1))):continue
            if monotonic()>begin+160:break
            seed=geom.entry_seed(c,dict(rise=a,lateral=b,turn=t),normal,extent)
            offer=fit(geom.search,c,reg,joint,wrist,patch,np.asarray(shoulder),limit,
                     monotonic()+4.,hand,ws._collision_pose(reg),seed,gap)
            sample=dict(fraction=fraction,direction=[a,b,t],delta_m=gap,samples=[],qualifies_for_dispatch=False)
            samples.append(sample)
            if not offer:sample["failure"]="no_entry"; continue
            command=deepcopy(original)
            command[0]["right"].update(xyz=offer["xyz"],xyzw=offer["xyzw"])
            for row in command:row["right"].update(express="world",delta_m=gap)
            trajectory.clear()
            try:
                control=evaluate(command)
                closing=next(r for r in trajectory if r["link"]=="hand" and r["side"]=="right" and r["segment"]==2)
                closure=check_hull(closing)
            except (ValueError,RuntimeError,KeyError,ArithmeticError) as err:
                sample["failure"]=str(err); continue
            sample.update(control_issues=control["issues"],end_visible=closure["certified"],
                          original_end_details={k:v for k,v in closure.items() if k!="groups"})
            if not closure["certified"]:continue
            for delta in headings:
                if monotonic()>begin+161:break
                buf=dict(movement=delta)
                sample["samples"].append(buf)
                waypoint=dict(seconds=1.16,right=dict(use_measured=True,express="world",
                                        delta_m=(base[:3,:3]@delta).tolist()))
                trajectory.clear()
                try:
                    isolated=evaluate([deepcopy(waypoint)])
                    buf.update(single=isolated["feasible"],role=isolated["motion_type"],
                          issues=isolated["issues"],source=signature(trajectory))
                    before_ref=checkpoint.copy()
                    if not isolated["feasible"] or isolated["motion_type"]!="inward": continue
                    trajectory.clear()
                    together=evaluate([waypoint,*deepcopy(command)])
                    buf.update(whole=together["feasible"],whole_issues=together["issues"],
                          wrist_mm=together.get("wrist_mm"),same_prefix=signature(trajectory)==buf["source"])
                    buf.update(identical_reference=checkpoint==before_ref,standalone=before_ref,
                             differences=sorted(k for k in before_ref if before_ref[k]!=checkpoint[k]))
                    if set(together["issues"])-{"view_coverage_insufficient"}:continue
                    rows=[r for r in trajectory if r["link"]=="hand" and r["side"]=="right"]
                    results=[check_hull(s) for s in rows[1:]]
                    buf["after_withdrawal"]=[{k:v for k,v in report.items() if k!="groups"} for report in results]
                except (ValueError,KeyError,ArithmeticError,RuntimeError) as exc:
                    buf.update(reason=str(exc)[:130])
    return dict(note,scope="current_exposure_kinematic_comparison_only",samples=samples,
        elapsed_s=monotonic()-begin,approval=False,physics_advanced=False)


def verify_all(root,allow,oven):return run(root,allow,oven,verify=True)


def verify_extra(root,allow,oven):return run(root,allow,oven,verify_extra=True)
