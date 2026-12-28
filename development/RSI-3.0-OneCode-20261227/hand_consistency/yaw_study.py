"""Revalidate rotated solutions on a single bound pose. Never dispatch."""
from time import monotonic
import numpy as np
from .sensors import bind
from .catalog import choices
from .yaw_family import variations,fit
from .angles import limits
from agent_hand_v2.common import pose,Budget
from agent_hand_v2.synthesis import ReachProvider
from agent_hand_v2.review.baseline import SOLVER
from agent_hand_v2.review.solver import scene_for
from agent_hand_v2.review.recorded_scene import assess


def run(root,allow,oven):
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    from rsi_oven2.entry_geometry import HandCloud
    from rsi_oven2.visibility import exposure_objects
    from rsi_agent_hand.common import frame
    p=screen.p
    ws=p.workspace
    cloud=HandCloud(provider.hands["right"],ws)
    target=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    obs=d["observation"]
    robot=obs["robot"]
    base=pose(robot["base_T"])
    palm=pose(robot["hands"]["right"]["fk"])
    mount=np.linalg.inv(pose(robot["hands"]["right"]["wrist_fk"]))@palm
    engine=ReachProvider(provider,root/"sweep",solver_sha256=SOLVER)
    samples=[r["args"] for r in d["calls"] if r["skill"]=="generate_grasps"][:1]
    samples+=list(choices(obs["vision"]["frame_id"]))
    records=[]
    begin=monotonic()
    total=0
    for index in (0,1,3,5,8,11,13,14,18,24,26):
        if index>=len(samples) or monotonic()>begin+154.:break
        request=samples[index]
        scene,q=scene_for(provider,obs,dict(request,intent='grasp',
             budget=dict(max_candidates=5,iterations=42,starts=12,timeout_ms=10000)),shoulders,allow,oven,patch=d["patch"])
        path=pose(scene.binding["world_T_object"]).copy()
        path[2,3]+=.093
        b=engine.generate(q,scene,Budget(10000),wrist_T_palm=mount.tolist(),upper_m=upper,fore_m=fore,
                   world_object_path=[path.tolist()],scale_m=.002,reserve_m=.003)
        before=monotonic()
        fresh,reason=variations(engine,q,scene,b,(-30,-20,-10,-40,-15,-25,-35,-45,-5,-50,15),path=[path],
          wrist_T_palm=mount,upper=upper,fore=fore,base=base,palm=palm,deadline=monotonic()+3.,limit=6)
        study=dict(offer=index,request=request,kind=scene.surface.kind,history=reason,
                 generated_ms=1000*(monotonic()-before),initial=len(b.get("candidates",[])),tests=[])
        records.append(study)
        for c in fresh+b.get("candidates",[]):
            hit=c["squeeze"][-1]
            geom=fit(frame(hit),scene.world,[path],shoulders["right"],upper,fore,mount,base,palm)
            if geom["wrist_turn_deg"]>95. or geom["flags"]:continue
            world=scene.world@frame(hit)
            fingers=cloud.points(engine.hands["right"].profile.vector(hit["joints_rad"]))
            visibility=limits(ws,ws.visibility,fingers@world[:3,:3].T+world[:3,3],"right",target)
            info=c["evidence"].get("orientation") or {}
            item=dict(id=c["id"],parent=info.get("parent"),angle=info.get("rotation_deg",0),
                 geometry=geom,occlusion=visibility,approved=False)
            if c in fresh and total<4:
                total+=1
                steps=[dict(seconds=1.36,right=dict(candidate=c["id"],stage="pregrasp")),
                     dict(seconds=.88,settle_s=.28,right=dict(candidate=c["id"],stage="squeeze"))]
                try:
                    res=assess(screen,steps,engine,c,shoulders,upper,fore)
                    item.update(issues=res["issues"],hits=res["hits"])
                except ValueError as exc:
                    item["error"]=str(exc)
            study["tests"].append(item)
    return dict(frame=counts,results=records,elapsed_s=monotonic()-begin,physics_steps=0,
             motion_authorized=False,independent_lift=None)
