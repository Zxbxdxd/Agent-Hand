"""One view, several explicit contact proposals. No solver result is executable."""
from math import cos,sin
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from agent_hand_v2.common import check, pose, Budget
from agent_hand_v2.review.baseline import SOLVER
from agent_hand_v2.review.solver import scene_for
from agent_hand_v2.synthesis import ReachProvider
from .sensors import bind


def choices(frame):
    for region in ("upper","body"):
        for style,pads,axis in [
              ("tripod","tim",None),("tripod","tim",(.26,-.25,-.25)),
              ("tripod","tim",(.26,-.57,-.35)),("tripod","tim",(-.2,-.25,-.08)),
              ("tripod","tmr",(.08,-.53,-.24)),("tripod","tim",(.78,-.35,-.08)),
              ("tripod","tim",(.96,.15,-.1)),("tripod","tim",(.06,.15,-.18)),
              ("tripod","tim",(.5,-.63,-.8)),("tripod","tim",(.6,-1.5,-.16)),
              ("tip_pinch","ti",(.08,-.53,-.24)),("tip_pinch","ti",(.05,.28,-.5)),
              ("power_wrap","",None)]:
            required=[dict(digit={"t":"thumb","i":"index","m":"middle","r":"ring"}[s],surface="pad") for s in pads]
            ci=dict(role="lift",loads=["gravity"])
            if required: ci["required"]=required
            req=dict(side="right",object_region=region,grasp_type=style,object_id="cup",observation_id=frame,
                     contact_intent=ci)
            if axis:
                a,b,c=axis
                req["grip_reference"]=dict(frame="pelvis",palm_normal=[sin(a),cos(a),b],
                                      wrist_to_knuckles=[cos(a),-sin(a),c])
            yield req


def distinct(screen, data, provider, upper, fore, shoulders, root, allow, oven, *, reserve=.003,scale=.002,limit=140,subset=None):
    from rsi_agent_hand.common import frame
    from rsi_oven2.palm_geometry import arm_geometry, pose_advice
    obs=data["observation"]
    robot=obs["robot"]
    palm=pose(robot["hands"]["right"]["fk"])
    mount=np.linalg.inv(pose(robot["hands"]["right"]["wrist_fk"]))@palm
    base=pose(robot["base_T"])
    engine=ReachProvider(provider,root/"analyze",solver_sha256=SOLVER)
    options=[r["args"] for r in data["calls"] if r["skill"]=="generate_grasps"][:1]
    offers=options+list(choices(obs["vision"]["frame_id"]))
    if subset is not None:
        offers=[offers[i] for i in subset if i<len(offers)]
    rows=[]
    candidates=[]
    signatures=set()
    began=monotonic()
    for index,req in enumerate(offers):
        if monotonic()>began+limit:break
        scene,normal=scene_for(provider,obs,dict(req,intent='grasp',
                budget=dict(max_candidates=5,iterations=42,starts=12,timeout_ms=10000)),shoulders,allow,oven,patch=data["patch"])
        p=pose(scene.binding["world_T_object"]).copy()
        p[:3,3]+=[0.,0.,.093]
        result=engine.generate(normal,scene,Budget(10000),wrist_T_palm=mount.tolist(),
                    upper_m=upper,fore_m=fore,world_object_path=[p.tolist()],scale_m=scale,reserve_m=reserve)
        outputs=[]
        for c in result.get("candidates",[]):
            check(engine.verify(c,scene.binding,request=normal)["status"]=="verified","invalid candidate")
            mats=[scene.world@frame(c[name][-1]) for name in ("pregrasp","grasp","squeeze")]
            def relative(t):
                return float(np.degrees(Rotation.from_matrix(t[:3,:3]@palm[:3,:3].T).magnitude()))
            def fit(t):
                spec=dict(xyz=t[:3,3],xyzw=Rotation.from_matrix(t[:3,:3]).as_quat())
                return pose_advice(arm_geometry(spec,shoulders["right"],mount,upper,fore,base))
            lifted=mats[-1].copy()
            lifted[2,3]+=.093
            solution=fit(mats[1])
            stages=list(map(fit,[mats[0],mats[-1],lifted]))
            state=np.concatenate([mats[1][:3,:].ravel(),list(c["squeeze"][-1]["joints_rad"].values())])
            key=tuple(np.round(state,4))
            k=len(candidates)
            record=dict(id=c["id"],offer=index,stages=stages,goal=solution,
                    turn_deg=list(map(relative,mats)),contacts=[item["link"] for item in c["contacts"]],
                    center=(np.linalg.inv(base)@mats[1])[:3].tolist(),all_pass=not any(d["flags"] for d in [solution,*stages]))
            if key not in signatures:
                signatures.add(key)
                candidates.append((record,c))
                outputs.append(k)
        rows.append(dict(index=index,request=req,status=result['status'],count=len(result.get("candidates",[])),new=outputs,
                     elapsed_ms=result.get("elapsed_ms"),starts=result.get("starts"),reason=result.get("reason"),rejections=result.get("failures")))
    return engine,rows,candidates


def run(root,allow,oven):
    from agent_hand_v2.review.recorded_scene import assess
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    t=monotonic()
    engine,rows,candidates=distinct(screen,d,provider,upper,fore,shoulders,root,allow,oven)
    valid=sorted([x for x in candidates if x[0]['all_pass']],key=lambda x:max(x[0]['turn_deg']))
    for record,c in valid[:6]:
        if monotonic()>t+195:break
        acts=[dict(seconds=1.12,right=dict(candidate=c['id'],stage="pregrasp")),
             dict(seconds=.88,settle_s=.28,right=dict(candidate=c['id'],stage="squeeze"))]
        try:
            record["nominal"]=assess(screen,acts,engine,c,shoulders,upper,fore)
        except (ValueError,KeyError,ArithmeticError) as exc:
            record["failure"]=str(exc)[:120]
    return dict(frame=counts,queries=rows,solutions=[x[0] for x in candidates],viable=len(valid),
         elapsed_s=monotonic()-t,scope="single-exposure offline comparison; no action",physics_steps=0,robot_output=False)
