"""Screen task-level arrival hypotheses at one shutter, without gait execution."""
from collections import Counter
import math
import time
import numpy as np

from agent_hand_v2.common import check, pose
from .sensors import bind


def five_at(screen, state):
    # The installed calibration expresses the free marker 120 mm along wrist X.
    # Read only the robot's own transforms at the archived public encoders.
    from rsi_sim2real.metatron_runtime import matrix
    from rsi_sim2real.metatron_walk import heading
    screen.robot = state
    q = screen.body()
    w = screen.p.workspace
    w.ik.poses(q)
    d = w.ik.scratch
    m = w.ik.m
    def body(name):
        return matrix(d,m.body("robot_1/"+name).id)
    sides=("left","right")
    offset=np.eye(4)
    offset[0,3]=.120
    wrists = [body(s+"_wrist_yaw_link") for s in sides]
    for s,t in zip(sides,wrists):
        check(np.allclose(t,state['hands'][s]['wrist_fk'],atol=.00001,rtol=0.),"measured wrist mismatch")
    five = np.array([body("torso_link")]+[body(s+"_ankle_roll_link") for s in sides]+[t@offset for t in wrists])
    mounts={s:np.linalg.inv(state['hands'][s]['fk'])@x for s,x in zip(sides,five[3:])}
    shoulders=np.array([body(s+"_shoulder_pitch_link")[:3,3] for s in sides])
    return q, five, dict(held=(),mount=mounts,shoulders=shoulders,base_heading=heading(pose(state["base_T"])))


def hypotheses(base,work,center,*,lineup=None):
    front=np.asarray(work["front"])[:2]
    toward=np.asarray(work["forward"])[:2]
    lateral=np.array([-toward[1],toward[0]])
    fwd=base[:2,0]/np.linalg.norm(base[:2,0])
    angle=math.atan2(toward[1]*fwd[0]-toward[0]*fwd[1],toward@fwd)
    depth=(front-base[:2,3])@toward
    span=(center[:2]-base[:2,3])@lateral
    check(depth>.60 and span>.42,"not far aisle")
    options=lineup or ((.602,.180,.19),(.636,.164,.19),(.643,.153,.19),
                           (.665,.13,.19),(.68,.12,.19),(.645,.15,.12),(.645,.15,.23))
    for limit,rel,aim in options:
        advance=min(limit,depth-rel)
        cross=min(span+.104,math.sqrt(.844**2-advance**2))
        displacement=toward*advance+lateral*cross
        yaw=float(np.clip(angle+aim,-.22,.235))
        yield limit, rel, aim, displacement, yaw


def inputs():
    # Plan using policy-native interpolation only. Spread waypoints across
    # short/high, forward and lateral families; stop before expensive plans.
    for x in (.145,.115,.195,.08):
        for y in (.148,.21,.265):
            for z in (.119,.063,.138):
                for slope,T in ((.51,1.26),(.20,1.72),(.72,1.89),(-.12,2.12),(.42,2.45)):
                    yield (x,y,z,slope,T)


def run(root,allow,oven,*,forward=False,priority=False,incline=None,azimuth=0.):
    screen, data, counts, _, _, _, _ = bind(root,allow,oven)
    from rsi_sim2real.metatron_walk import generate
    from rsi_oven2.transit import project
    obs=data["observation"]
    state=obs["robot"]
    q, five, kwargs=five_at(screen,state)
    p=screen.p
    center=pose(obs["vision"]["registered"]["cup"]["world_T_object"])[:3,3]
    witnesses=[]
    original=p.workspace.check
    def inspect(report,segment,side,link,boxes,objects,**options):
        n=len(report["hits"])
        original(report,segment,side,link,boxes,objects,**options)
        witnesses.extend(report["hits"][n:])
    p.workspace.check=inspect
    trials=[]
    began=time.monotonic()
    budget=138.
    proposals=[(.14,.16,.116,.56,1.46),(.14,.152,.128,.45,1.46),
               (.145,.16,.115,.24,1.6),(.108,.15,.13,.3,1.5),(.095,.152,.125,.54,1.42),
               (.085,.14,.112,.56,1.43),(.113,.154,.137,.79,1.6),(.139,.18,.127,.69,1.35)]
    cases=list(hypotheses(pose(state["base_T"]),data["worktop"],center))
    if data.get("stance") and not data["stance"]["args"].get("held"):
        proposals=list(inputs())
        theta=kwargs["base_heading"]
        R=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
        origin=data["stance"]["args"]
        cases=[(None,None,None,R@origin["xy_m"],origin["yaw_rad"])]
    if forward or priority:
        proposals=[(.115,.21,.063,.42,2.45),(.080,.21,.063,.42,2.45),(.145,.21,.063,.72,1.89),
               (.115,.148,.119,.42,2.45),(.145,.148,.119,.42,2.45),(.14,.16,.116,.56,1.46),
               (.115,.265,.063,.72,1.89),(.08,.265,.063,.42,2.45)]
        if incline is not None:
            proposals=[(.115,.21,.07,.20,2.45),(.08,.21,.097,.14,2.45),
                       (.12,.153,.107,.21,2.45),(.142,.205,.08,.19,2.10),
                       (.08,.20,.103,.04,1.95),(.13,.169,.117,.21,1.98)]
        if incline and incline>.7:
            proposals=[(.135,.208,.098,.035,2.45),(.120,.21,.092,-.025,2.45),
                       (.095,.199,.11,.08,2.4),(.105,.159,.103,.05,2.3),
                       (.084,.204,.12,.10,2.18),(.15,.171,.109,.02,2.18)]
        if incline and incline<0.:
            proposals=[(.126,.193,.108,.20,2.45),(.114,.209,.114,.088,2.45),
                       (.084,.208,.105,.112,2.4),(.102,.16,.124,.20,2.4),
                       (.15,.173,.111,.20,2.45),(.08,.167,.085,.30,2.1)]
        if azimuth:
            proposals=[(.174,.157,.105,.045,2.45),(.147,.147,.119,.12,2.45),
                       (.196,.158,.110,.115,2.45),(.124,.153,.128,.12,2.45),
                       (.142,.186,.107,.11,2.45),(.09,.20,.11,.12,2.38)]
        rows=[(.636,.164,.19),(.66,.135,.23),(.67,.125,.26),(.686,.116,.269),(.702,.101,.269)]
        cases=[]
        for vals in hypotheses(pose(state["base_T"]),data["worktop"],center,lineup=rows):
            a,b,c,delta,yaw=vals
            for variation,angle in (([.0,.0],.0),([.033,-.025],.04),([-.033,.025],-.04)):
                cases.append((a,b,c,delta+variation,yaw+angle))
    if priority:
        from .palm_priority import select
    for limit,margin,aim,delta,yaw in cases:
        reference=generate(five,delta,yaw,edge=data["worktop"],**kwargs)
        items=[]
        if priority:
            p.out=root
            value,receipt=project(reference,state["hands"],proposals[0],.02)
            receipt.update(frame_id=p.frame,observation_id=p.frame)
            now=time.monotonic()
            selected,proof=select(p,q,reference,value,receipt,state["hands"],proposals[1:],1.75,incline,azimuth)
            phase=dict(index=proof["route_index"],angle=proof.get("initial_change_rad"),time_ms=(time.monotonic()-now)*1000,report=proof["route_checks"],full=False)
            try:
                baseline=p.workspace.check_stance(p,q,selected)
                phase["full"]=baseline.get("held_clearance")=="not_applicable"
            except ValueError as e:
                phase["reason"]=str(e)
            trials.append(dict(limit=limit,margin=margin,aim=aim,delta=delta.tolist(),yaw=yaw,n=reference.n,order=phase))
            continue
        for index,params in enumerate(proposals):
            witnesses.clear()
            if time.monotonic()>began+budget:break
            row=dict(index=index)
            try:
                ref,proof=project(reference,state["hands"],params,.02)
                check(proof["before"]==proof["after"],"body changed")
                reply=p.workspace.check_stance(p,q,ref)
                row["screened"]=reply["held_clearance"]=="not_applicable"
            except ValueError as e:
                row.update(screened=False,reason=str(e))
            if witnesses:row["hits"]=witnesses[:6]
            items.append(row)
        trials.append(dict(limit=limit,margin=margin,aim=aim,delta=delta.tolist(),yaw=yaw,n=reference.n,items=items))
    return dict(frame=counts,logged=data.get("stance",{}).get("args") if data.get("stance") else None,assumptions="no navigation error or tracking error; full live preflight mandatory",
            proposals=proposals,trials=trials,elapsed_s=time.monotonic()-began,physics_steps=0,
            new_exposures=0,motion_authorized=False,robot_output=False)


def sweep(root,allow,oven):
    return run(root,allow,oven,forward=True)


def rank(root,allow,oven):return run(root,allow,oven,priority=True)


def incline(root,allow,oven):return run(root,allow,oven,priority=True,incline=.57)


def open_hand(root,allow,oven):return run(root,allow,oven,priority=True,incline=.78)


def dorsal(root,allow,oven):return run(root,allow,oven,priority=True,incline=-1.32)


def bearing(root,allow,oven):return run(root,allow,oven,priority=True,incline=-.38,azimuth=-.54)
