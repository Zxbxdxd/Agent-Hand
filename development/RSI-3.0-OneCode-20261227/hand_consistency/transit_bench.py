"""Bounded test of a task-relative empty-hand lift at recorded stance input."""
from __future__ import annotations
from time import monotonic
import numpy as np
from .sensors import bind
from .aisle import five_at


def run(root,allow,oven,*,left=False,delay=0.,early=False,angles=False,ingress=False,speed=False,late=False,avoid=False):
    screen,data,counts,*_=bind(root,allow,oven)
    from rsi_sim2real.metatron_walk import generate
    from rsi_oven2.transit import project
    from .palm_priority import sample_risk
    from .incline import angle_pose
    p=screen.p
    robot=data["stance"]["robot"]
    request=data["stance"]["args"]
    q,five,extra=five_at(screen,robot)
    theta=extra["base_heading"]
    R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    reference=generate(five,R@request["xy_m"],request["yaw_rad"],edge=data["worktop"],**extra)
    ws=p.workspace
    hands=robot["hands"]
    ws.ik.poses(q)
    initial=ws.sample(ws.ik.scratch)
    cache={}
    opts=[[.152,.175,.106,.16,2.45],[.114,.209,.114,.088,2.45],[.084,.208,.105,.112,2.4],
          [.102,.16,.124,.2,2.4],[.15,.173,.111,.2,2.45],[.08,.167,.085,.3,2.1]]
    opts+= [[x,y,h,angle,s] for s in (1.28,1.62,1.92,2.25,2.78) for x,y,h,angle in
            ((.112,.188,.110,.152),(.082,.149,.125,.11),(.143,.163,.132,.085),(.084,.208,.105,.112),
            (.147,.234,.082,.078),(.090,.184,.06,.26),(.087,.208,.025,.135),(.143,.192,.115,.21))]
    if left:
        from .free_palm import widen
        options=opts[:6]+[opts[i] for i in (23,27,31)]
        opts=[(x,w) for w in (.209,.222,.233) for x in options]
    if early:
        from .early_left import separate
        right_options=[[.152,.175,.106,.16,2.45],[.135,.187,.118,.12,2.45],[.142,.187,.106,.108,2.30]]
        opts=[(right,[x,y,z,.11,time]) for right in right_options for time in (1.22,1.28,1.36)
                for x,y,z in ((.082,.149,.125),(.078,.142,.134),(.095,.153,.128))]
    if angles:
        from .free_palm import widen
        opts=[(base,roll,turn) for base in ([.152,.175,.106,.16,2.45],[.146,.167,.109,.035,2.45],
                          [.141,.15,.093,-.080,2.35],[.134,.15,.103,.0,2.4])
                  for roll in (-1.32,-1.40,-1.48) for turn in (.0,.10,.185,.25,-.12)]
    if ingress:
        from .free_palm import widen
        from .ingress import join
        base=opts[0]
        opts=[(base,entry,second) for second in (1.36,1.62,1.87)
             for entry in (opts[23],opts[27],opts[31],opts[3],opts[7],opts[2])]
    if speed:
        opts=[(base,[x,y,z,lift,seconds],1.36)
           for x,y,z,lift in ((.082,.149,.125,.11),(.065,.144,.135,.05),
                (.117,.144,.134,.04),(.071,.178,.102,.14),(.115,.18,.042,.30),
                (.06,.223,.055,.24),(.11,.145,.07,-.05),(.125,.202,.115,.185))
           for seconds in (1.22,1.36,1.54,1.75)]
    if late:
        from .registered_transit import first as registered_hit
        from .free_palm import widen
        opts=[opts[0]]+[[x,y,z,lift,2.45]for x in (.146,.134,.122,.109)for y in (.175,.188,.205)
                     for z,lift in ((.106,.16),(.122,.215))]
    if avoid:
        common=[.146,.175,.106,.16,2.45]
        opts=[(common,[x,y,z,s,t])for x,y,z,s in ((.115,.18,.042,.30),(.093,.146,.094,.17),
           (.080,.161,.083,-.04),(.115,.244,.053,.12),(.067,.253,.116,.08),(.173,.25,.119,.4),
           (.070,.20,.025,.45),(.070,.153,.102,.45),(.075,.144,.122,-.08),(.168,.152,.095,.08))
           for t in (1.25,1.57,1.95,2.50)]
    t=monotonic()
    reports=[]
    count=0
    for slot,values in enumerate(opts):
        if monotonic()-t>129:break
        width=None
        if left:values,width=values
        if early:values,entry=values
        if angles:values,incline,azimuth=values
        if ingress:values,entry,second=values
        row=dict(slot=slot,values=values,preview=None,width=width)
        reports.append(row)
        try:
            task,proof=project(reference,hands,values,.02)
            ref,proof=angle_pose(task,reference,proof,hands,incline if angles else -1.32,azimuth if angles else 0.)
            if angles:
                row.update(incline=incline,azimuth=azimuth,amount=proof["initial_change_rad"])
                ref,proof=widen(ref,reference,hands,proof,.209,wait_s=1.36)
            if ingress:
                ref,proof=widen(ref,reference,hands,proof,.195 if speed else .209,wait_s=1.36)
                ref,proof=join(ref,reference,hands,proof,entry,second)
                row.update(entry=entry,delay=second,identical_arrival=proof["arrival_unchanged"])
            if left:ref,proof=widen(ref,reference,hands,proof,width,wait_s=delay)
            if early:
                ref,proof=separate(ref,reference,hands,proof,entry,.195 if avoid else .209,1.36)
                row["entry"]=entry
            if late:
                ref,proof=widen(ref,reference,hands,proof,.195,wait_s=1.36)
                row["registered"]=registered_hit(p,initial,ref)
            result=sample_risk(p,initial,ref,cache)
            row.update(result)
            if avoid or late or ingress or (slot<6 and not left) or (count<(14 if left else (60 if angles else 8)) and not result["sample_hits"]):
                if not result["sample_hits"]:count+=1
                answer=ws.check_stance(p,q,ref)
                row.update(preview=answer.get("held_clearance")=="not_applicable")
        except ValueError as exc:
            row.update(preview=False,error=str(exc))
    return dict(frame=counts,scope="recorded_gait_reference_estimate",delay_s=delay,stance=request,report=reports,
          physics_steps=0,motion_authorized=False,elapsed_s=monotonic()-t)


def left(root,allow,oven):return run(root,allow,oven,left=True)


def delayed(root,allow,oven):return run(root,allow,oven,left=True,delay=1.36)


def early(root,allow,oven):return run(root,allow,oven,early=True)


def angles(root,allow,oven):return run(root,allow,oven,angles=True)


def ingress(root,allow,oven):return run(root,allow,oven,ingress=True)


def rapid(root,allow,oven):return run(root,allow,oven,ingress=True,speed=True)


def late(root,allow,oven):return run(root,allow,oven,late=True)


def avoid(root,allow,oven):return run(root,allow,oven,early=True,avoid=True)
