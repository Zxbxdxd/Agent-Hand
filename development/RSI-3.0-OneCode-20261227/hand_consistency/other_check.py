"""Check other-hand box aggregation on a signed candidate and same-shutter hand pose."""
from time import monotonic
from scipy.spatial.transform import Rotation
import numpy as np
from .nominal import solve,traces
from .transport import read
from .compact_entry import choose
from .opposite import per_link
from .block_bounds import certify
from . import geometry_projection
from agent_hand_v2.review.solver import arms


def run(root,allow,oven):
    t=monotonic()
    screen,d,note,engine,c,request,evaluate=solve(root,allow,oven)
    from rsi_oven2 import entry_geometry as geom,palm_geometry as g
    from rsi_agent_hand.common import frame
    ws=screen.p.workspace
    state=screen.robot
    reg=screen.p.registrations["cup"]
    patch=d["patch"]
    hand=engine.hands["right"]
    wrist=state["hands"]["right"]
    cloud=geom.HandCloud(hand,ws)
    shoulder=arms(dict(robot=state),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))["right"]
    span=c["evidence"]["reach_context"]
    inactive=geom.HandCloud(engine.hands["left"],ws).world(state["hands"]["left"])
    off=np.array(request[-1]["right"].get("delta_m",[0.,0.,0.]))
    T=np.array(reg["world_T_object"])
    seed=geom.entry_seed(c,dict(rise=.65,lateral=-.9,turn=.15),np.asarray(patch["normal_object"]),
                  float(np.max(np.ptp(reg["profile"]["bounds"],axis=0))))
    chosen=choose(geom.search,c,reg,hand,wrist,patch,np.asarray(shoulder),
                  (span["upper_m"],span["fore_m"]),monotonic()+3.,cloud,ws._collision_pose(reg),seed,off,ws)
    summary=dict(frame=note["frame"],candidate=c["id"],elapsed_s=None,physics_steps=0,
                  origin_offer_verified=note["matched_id"],motion_authorized=False,robot_output=False,tests=[])
    if not chosen:return dict(summary,error="no_compact_entry",elapsed_s=monotonic()-t)
    start=np.array(wrist["fk"])
    pre=np.eye(4)
    pre[:3,:3]=Rotation.from_quat(chosen["xyzw"]).as_matrix()
    pre[:3,3]=chosen["xyz"]+off
    end=T@frame(c["squeeze"][-1])
    end[:3,3]+=off
    z=np.linspace(0.,1.,17)
    a=hand.profile.vector(c["pregrasp"][-1]["joints_rad"])
    b=hand.profile.vector(c["squeeze"][-1]["joints_rad"])
    for j,(x,y,u,v) in enumerate(((start,pre,np.asarray(wrist['command_rad']),a),(pre,end,a,b)),1):
        track=geom.poses(x,y,z)
        world=geom.boxes(cloud.span(u,v,z),track)
        pivot=g._path_margin(z,track,{})(world)
        if j==1:
            world=np.concatenate([cloud.world(wrist)[None],world])
            pivot=np.pad(pivot,((1,0),(0,0)))
        lo,hi=g.sweep_bounds(world,np.maximum(g._arc_margin(world),pivot))
        wide=g.overlap(lo,hi,inactive.min((0,1)),inactive.max((0,1)))
        revised=per_link(g,lo,hi,inactive)
        gap=np.maximum(lo[...,None,:]-inactive.max(1),inactive.min(1)-hi[...,None,:]).max(-1)
        summary['tests'].append(dict(segment=j,total=int(wide.size),global_box=int(wide.sum()),
            per_link=int(revised.sum()),minimum_axis_gap_mm=float(gap.min()*1e3)))
    request[0]["seconds"]=1.36
    request[0]["right"].update(xyz=chosen["xyz"],xyzw=chosen["xyzw"],delta_m=off.tolist(),express="world")
    motion=[]
    traces(screen,motion)
    out=evaluate(request)
    path=next(r for r in motion if r["side"]=="right" and r["link"]=="hand" and r["segment"]==2)
    proof=certify(ws,ws.visibility,"right",path["boxes"],path["margin"],projection=geometry_projection,
                    axis=g._box_axes,deadline=monotonic()+8.)
    return dict(summary,elapsed_s=monotonic()-t,full_issues=out["issues"],full_hits=out["hits"],
             closure_coverage={k:v for k,v in proof.items()if k!="groups"})
