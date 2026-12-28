"""Visible-arc contact proposals in the measured cylinder frame, using original public arguments."""
from time import monotonic
from math import sin,cos,radians
from collections import Counter
import numpy as np

from .sensors import bind
from .angles import limits
from .yaw_family import fit
from agent_hand_v2.common import pose,Budget
from agent_hand_v2.review.baseline import SOLVER
from agent_hand_v2.review.solver import scene_for
from agent_hand_v2.synthesis import ReachProvider


def suggestions(data,fine=False,straight=False):
    reg=data["observation"]["vision"]["registered"]["cup"]
    b=pose(data["observation"]["robot"]["base_T"])
    t=pose(reg["world_T_object"])
    bound=np.asarray(reg["profile"]["bounds"])
    radial=t[:3,:3].T@(b[:3,3]-t[:3,3])
    radial[2]=0.
    radial/=np.linalg.norm(radial)
    lateral=np.cross(radial,[0.,0.,1.])
    mid=bound.mean(0)
    radius=.5*min(np.ptp(bound,axis=0)[:2])
    dz=.5*(bound[1,2]-bound[0,2])
    grid=((72,.72,.10),(63,.72,.13),(81,.72,.10),(58,.53,.06),(77,.45,.18),(68,.75,-.10))
    if fine:
        grid=[(theta,level,width) for theta in (50,57,62,68,75) for level,width in
                   ((.53,.055),(.42,.11),(.62,.08),(.72,.045),(.61,-.095),(.71,.10))]
    if straight:
        grid=[(theta,z,height) for theta in (58,67,74,81,86) for z,height in ((.55,.05),(.73,.10),(.49,-.10),(.35,.08))]
    for theta,level,spread in grid:
        for side in ((1.,) if fine or straight else (1.,-1.)):
            for twist in ((-3.,-11.,-18.,-26.,3.) if straight else
                          (-18.,-23.,-28.,-33.,-39.) if fine else (0.,-21.,21.)):
                fingers=[]
                for s,digit in ((side,"thumb"),(-side,"index")):
                    phi=radians(theta*s+twist)
                    normal=cos(phi)*radial+sin(phi)*lateral
                    point=mid+.93*radius*normal+np.r_[0.,0.,(level+(spread if digit=="thumb" else -spread))*dz]
                    fingers.append(dict(digit=digit,surface="pad",point_object_m=point.tolist(),
                                      normal_object=normal.tolist(),tolerance_m=.009,angular_tolerance_rad=.78))
                request=dict(side="right",grasp_type="tip_pinch",object_region="upper",object_id="cup",
                       observation_id=reg["observation_id"],contact_intent=dict(role="lift",loads=["gravity"],required=fingers),
                       grip_reference=dict(frame="pelvis",palm_normal=[.15,.95,-.52],wrist_to_knuckles=[.98,-.21,-.32]))
                yield [theta,level,spread,side,twist],request


def run(root,allow,oven,*,fine=False,straight=False,baseline=False,optical=None,measure_offset=False,roi=None,angles=()):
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
    engine=ReachProvider(provider,root/"arc",solver_sha256=SOLVER)
    outputs=[]
    begin=monotonic()
    if straight:
        from .flexion import conditioned
        engine.fit=conditioned(engine.fit,mount,fore,band=.075,scale=.004)
    if optical:
        from .optical_fit import measured,configured
        focus_mask=target
        if roi is not None:
            from .surface_window import window
            registration=p.registrations["cup"]
            focus_mask,window_metrics=window(ws.visibility,target,registration["world_T_object"],
                                registration["profile"]["bounds"],reserve=roi)
        projection=measured(ws.visibility,focus_mask,pose(obs["vision"]["registered"]["cup"]["world_T_object"]))
        engine.fit=configured(engine.fit,projection,scale=optical,margin=.00035)
    if measure_offset:
        from .support_offset import proposal
        reg=p.registrations["cup"]
        hint=proposal(reg,d["patch"],ws.visibility.sensor[:3,3],limit=.009,reserve_fraction=.6)
    for rule,req in suggestions(d,fine,straight or baseline):
        if optical and (rule[0] not in (58,67,74) or rule[4] not in (-11.,-18.,-26.)):continue
        if angles and not (rule[1]==.73 and (rule[0],rule[4]) in ((58,-18.),(67,-11.),(74,-11.))):continue
        if monotonic()>begin+165.:break
        scene,q=scene_for(provider,obs,dict(req,intent="grasp",
                 budget=dict(max_candidates=5,iterations=42,starts=12,timeout_ms=10000)),shoulders,allow,oven,patch=d["patch"])
        path=pose(scene.binding["world_T_object"]).copy()
        path[2,3]+=.093
        b=engine.generate(q,scene,Budget(10000),wrist_T_palm=mount.tolist(),upper_m=upper,fore_m=fore,
                   world_object_path=[path.tolist()],scale_m=.002,reserve_m=.003)
        row=dict(rule=rule,failures=b.get("failures"),ms=b.get("elapsed_ms"),status=b["status"],candidates=[])
        outputs.append(row)
        pool=b.get("candidates",[])
        if pool and angles:
            from .yaw_family import variations
            more,counts_by=variations(engine,q,scene,b,angles,path=[path],wrist_T_palm=mount,
                    upper=upper,fore=fore,base=base,palm=palm,deadline=monotonic()+12.,limit=24)
            row.update(rotated=len(more),causes=counts_by)
            pool=pool+more
        for c in pool:
            engine.verify(c,scene.binding,request=q)
            hit=c["squeeze"][-1]
            pose_row=fit(frame(hit),scene.world,[path],shoulders["right"],upper,fore,mount,base,palm)
            sample=dict(id=c["id"],pose=pose_row,turn=(c["evidence"].get("orientation") or {}).get("rotation_deg",0.))
            if not pose_row["flags"] and pose_row["wrist_turn_deg"]<=105.:
                world=scene.world@frame(hit)
                fingers=cloud.points(provider.hands["right"].profile.vector(hit["joints_rad"]))
                sampled=limits(ws,ws.visibility,fingers@world[:3,:3].T+world[:3,3],"right",target)
                sample.update(ray=sampled)
                if measure_offset and hint:
                    adjusted=fingers@world[:3,:3].T+world[:3,3]+hint["delta_m"]
                    shifted=limits(ws,ws.visibility,adjusted,"right",target)
                    shifted.pop("parts")
                    sample["wrist_projection"]=shifted
            row["candidates"].append(sample)
    return dict(frame=counts,offers=outputs,roi=roi,elapsed_s=monotonic()-begin,robot_output=False,physics_steps=0,
                motion_authorized=False)


def dense(root,allow,oven):return run(root,allow,oven,fine=True)


def straight(root,allow,oven):return run(root,allow,oven,straight=True)
def baseline(root,allow,oven):return run(root,allow,oven,baseline=True)


def cone(root,allow,oven):return run(root,allow,oven,straight=True,optical=.0016)
def tight(root,allow,oven):return run(root,allow,oven,straight=True,optical=.00070)


def measured_offset(root,allow,oven):return run(root,allow,oven,straight=True,optical=.00098,measure_offset=True)


def soft(root,allow,oven):return run(root,allow,oven,straight=True,optical=.00160,measure_offset=True)

def windowed(root,allow,oven):
    return run(root,allow,oven,straight=True,optical=.00098,measure_offset=True,roi=.009)

def small(root,allow,oven):
    return run(root,allow,oven,straight=True,optical=.00098,measure_offset=True,roi=.009,
               angles=(4.,-4.,8.,-8.,12.,-12.,16.,-16.,20.,-20.))
