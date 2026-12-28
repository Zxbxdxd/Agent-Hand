"""Compare free left shoulder posture during a right-hand adjustment.

All comparisons use the same measured joints, task-space start, right-side
request, signed public plan and frame. No trajectory is sent to a controller.
"""
from copy import deepcopy
from itertools import product
from time import monotonic
import numpy as np
from .sensors import bind
from .nominal import traces
from .transport import read
from .distance import interval,cloud
from agent_hand_v2.review.recorded_scene import assess
from agent_hand_v2.review.solver import arms


def geometry(ws,side):
    model=ws.ik.m
    def collision(name):
        body=model.body("robot_1/"+name).id
        ids=np.flatnonzero((model.geom_bodyid==body)&((model.geom_contype!=0)|(model.geom_conaffinity!=0)))
        if not 0<len(ids)<=12 or model.body_rootid[body]!=ws.ik.root:
            raise ValueError("unsupported shoulder body count "+name+" "+str(len(ids)))
        return list(map(int,ids))
    return list(product(collision("torso_link"),collision(side+"_shoulder_yaw_link")))


def measure(ws,q,ids):
    ws.ik.poses(q)
    model=ws.ik.m
    data=ws.ik.scratch
    import mujoco
    result=[]
    for i,j in ids:
        raw=float(mujoco.mj_geomDistance(model,data,i,j,.024,None))
        if raw==0. and all(model.geom_type[g]==7 for g in (i,j)):
            gap=interval(cloud(model,data,i),cloud(model,data,j))
            if gap and gap["bound_m"]>0.:
                result.append([1000.*gap["bound_m"],1000.*gap["upper_m"],i,j])
                continue
        result.append([1000.*raw,1000.*raw,i,j])
    return min(result)


def run(root,allow,oven):
    screen,d,frame,provider,upper,fore,_=bind(root,allow,oven)
    p=screen.p
    ws=p.workspace
    pre=next(call for call in d["calls"] if call.get("assessed") and
          len(call["args"]["segments"])==1 and "right" in call["args"]["segments"][0] and
          not call["args"]["segments"][0]["right"].get("candidate"))
    state=screen.robot=deepcopy(pre["robot"])
    snap=pre['assessed']
    state.update(q_rad=snap["q"],base_T=snap["base"],time_s=snap["time_s"])
    for key,hand in state["hands"].items():
        hand.update(fk=snap["fk"][key],wrist_fk=snap["wrist_fk"][key],encoder_rad=snap["finger_read"][key])
        screen.mounts[key]=np.asarray(snap["mounts"][key])
    origins={k:np.asarray(t)for k,t in snap["held_goals"].items()}
    robot=read(root/"robot-only.json")
    axes=read(root/"oven-static-axes.json")
    shoulder=arms(dict(robot=state),robot,axes)
    base=np.asarray(state["base_T"])
    left=np.asarray(state["hands"]["left"]["fk"])
    current=base[:3,:3].T@(left[:3,3]-shoulder["left"])
    request=pre["args"]["segments"]
    trace=[]
    traces(screen,trace)
    ids=geometry(ws,"left")
    first=measure(ws,screen.body(),ids)
    results=[]
    t=monotonic()
    moves=[None,[.0,.0,.0],[-.035,.046,.045],[-.04,.06,.032],[-.036,.072,.034],
              [-.035,.08,.056],[-.051,.059,-.018],[-.04,.062,.012],[-.062,.073,.0],
              [-.017,.072,.053],[-.015,.035,.033],[-.01,.04,.045],
              [-.065,.072,.035],[-.064,.08,.064],[-.035,.066,.068]]
    for i,data in enumerate(moves):
        for mode in (("fixed",) if i<=1 else ("fixed","toward")):
            if monotonic()-t>128:break
            row=dict(left_delta=data,axis=mode)
            results.append(row)
            cmd=deepcopy(request)
            if data is not None:
                a=np.array(data)
                row["monotone_requested"]=bool((current+a)@a<=1.e-9)
                delta=base[:3,:3]@a
                command=dict(use_measured=True,express="world",delta_m=delta.tolist())
                if mode=="toward":
                    angle=[.0,-.08,.16]
                    command["rotvec"]=(base[:3,:3]@angle).tolist()
                cmd[0]["left"]=command
            trace.clear()
            try:
                info=assess(screen,cmd,provider,None,shoulder,upper,fore,origins=origins)
                row.update({k:info[k]for k in ("feasible","issues","wrist_mm","tilt_margin_deg","motion_type","hits","clearance_mm")})
                path=trace[0]["states"]
                row["near_end"]=[measure(ws,q,ids) for q in path[[1,len(path)//2,-1]]]
            except (ValueError,RuntimeError,ArithmeticError) as exc:
                row["error"]=str(exc)[:106]
    return dict(frame=frame,elapsed_s=monotonic()-t,beam="known_robot_only",original=request,shift=current.tolist(),
             measured_at_start=first,analysis=results,source_call=pre["sequence"],authority=False,physics_steps=0)

def after(root,allow,oven):
    from .sealed_sweep import checked
    from .distance import certificate
    import mujoco
    screen,d,counts,rec,arrays,q=checked(root,allow,oven)
    p=screen.p
    ws=p.workspace
    model=ws.ik.m
    ids=geometry(ws,"left")
    keys=arrays["robot_indices"]
    samples=[]
    def report(name,q):
        ws.ik.poses(q)
        box=ws.ik.scratch
        gaps=[]
        for i,j in ids:
            a,b=[cloud(model,box,g) for g in (i,j)]
            bracket=interval(a,b) if a is not None and b is not None else None
            witness=certificate(model,box,i,j) if bracket else None
            row=dict(ids=[i,j],mesh=bracket,certified=witness.get("certified_lower_m") if witness else None,
                    directions=[name for name in ("torso_arm","arm_torso")])
            for width in (.006,.024):
                row["raw_"+str(width)]=[1000.*mujoco.mj_geomDistance(model,box,s,t,width,None)for s,t in ((i,j),(j,i))]
            gaps.append(row)
        samples.append(dict(kind=name,pairs=gaps))
    screen.robot=deepcopy(d["identity"]["before"])
    report("shutter",screen.body())
    screen.robot=deepcopy(q["robot"])
    report("readout",screen.body())
    z=screen.body()
    path=arrays["arm_1"]
    for index in sorted(set([0,1,5,len(path)//3,2*len(path)//3,len(path)-1])):
        z[keys]=path[index]
        report("reference_"+str(index),z.copy())
    return dict(frame=counts,scope="measured_and_preview_only",report=samples,
            physics_steps=0,motion_authorized=False,robot_output=False)
