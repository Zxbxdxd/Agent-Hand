"""Exercise the same on-line optical ordering on verified recordings."""
from time import monotonic
import numpy as np
from .sensors import bind
from .catalog import choices
from .optical_order import extend
from agent_hand_v2.review.solver import scene_for
from agent_hand_v2.review.baseline import read,SOLVER
from agent_hand_v2.common import pose,Budget
from agent_hand_v2.synthesis import ReachProvider
import json


def run(root,allow,oven):
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    p=screen.p
    p.out=root
    obs=d["observation"]
    robot=obs["robot"]
    base=pose(robot["base_T"])
    palm=pose(robot["hands"]["right"]["fk"])
    mount=np.linalg.inv(pose(robot["hands"]["right"]["wrist_fk"]))@palm
    engine=ReachProvider(provider,root/"sweep",solver_sha256=SOLVER)
    samples=list(choices(obs["vision"]["frame_id"]))
    output=[]
    begin=monotonic()
    for idx in (10,0,13,23):
        scene,q=scene_for(provider,obs,dict(samples[idx],intent='grasp',
            budget=dict(max_candidates=5,iterations=42,starts=12,timeout_ms=10000)),shoulders,allow,oven,patch=d["patch"])
        target=pose(scene.binding["world_T_object"]).copy()
        target[2,3]+=.093
        args=dict(wrist_T_palm=mount.tolist(),upper_m=upper,fore_m=fore,
                    world_object_path=[target.tolist()],scale_m=.002,reserve_m=.003)
        budget=Budget(10000)
        batch=engine.generate(q,scene,budget,**args)
        if batch["status"]!="completed":continue
        raw=[c["id"] for c in batch["candidates"]]
        ordered=extend(engine,p,scene,q,args,base,palm,batch,budget,[-34,-28,-21,-13,-8,-40,-48,-55])
        valid=[engine.verify(c,scene.binding,request=q)["status"] for c in ordered["candidates"]]
        order=[c["id"] for c in ordered["candidates"]]
        output.append(dict(request=idx,raw=raw,ordered=order,verification=valid,deadline=budget.receipt()))
    f=p.out/"orientation.jsonl"
    capture=[json.loads(s)for s in f.read_text().splitlines()] if f.exists() else []
    return dict(frame=counts,results=output,checks=capture,elapsed_s=monotonic()-begin,physics_steps=0,motion_authorized=False)
