"""Test a specific advisory false-negative hypothesis without executing an action."""
from time import monotonic
from functools import partial
import numpy as np
from .nominal import solve,traces
from .free_sweep_rank import poses
from .sealed_sweep import load
from agent_hand_v2.common import check


def run(root,allow,oven,*,variant=False):
    screen,d,note,engine,c,command,evaluate=solve(root,allow,oven)
    from rsi_oven2 import palm_geometry as g
    t=monotonic()
    ws=screen.p.workspace
    rec,arrays=load(allow,d["identity"],note["original_sequence"])
    start=arrays["right_hand_1_boxes"][0]
    b=np.array(screen.robot["base_T"])
    side="right"
    hand=screen.robot["hands"][side]
    h=np.array(hand['fk'])
    vec=np.array([-.026,.087,.016,-.48,-.15,.25] if variant else [-.026,.087,.016,-.45,-.17,.245])
    centers,spin=poses(b,h[:3,3],vec,bend=False)
    local=start-h[:3,3]
    path=np.einsum("ijk,abk->iabj",spin.as_matrix(),local)+centers[:,None,None]
    rate=(spin[1:]*spin[:-1].inv()).magnitude()
    radius=np.linalg.norm(local,axis=-1).max(1)
    err=np.maximum(g._arc_margin(path),radius[None,:]*rate[:,None]**2/8.)+.00001
    ref=partial(ws._mesh_gap,'right','hand')
    witness={}
    hit=g.depth_hit(path,ws.tree,margin=err,refine=True,mesh_gap=ref,witness=witness)
    action=dict(seconds=1.58,settle_s=.36,
              right=dict(use_measured=True,express="world",delta_m=(b[:3,:3]@vec[:3]).tolist(),rotvec=(b[:3,:3]@vec[3:]).tolist()),
              left=dict(use_measured=True,express="world",delta_m=(b[:3,:3]@[-.010,.032,.012]).tolist()))
    buffer=[]
    traces(screen,buffer)
    report=evaluate([action])
    item=next(s for s in buffer if s['side']=='right' and s['link']=='hand')
    real=item['boxes']
    check(len(real)>2,"unavailable wrist reference")
    data=dict(frame=note["frame"],nominal_hypothesis=vec.tolist(),source=rec["file"],
         measured_finger_error_rad=np.subtract(hand["encoder_rad"],hand["command_rad"]).tolist(),
         observed_samples=len(real),estimated_samples=len(path),
         start_difference_mm=float(1000*np.max(np.abs(start-real[0]))),
         end_corner_mm=float(1000*np.max(np.linalg.norm(real[-1]-path[-1],axis=2))),
         estimated_hit=None if hit is None else [int(i)for i in hit],preview_issues=report['issues'],
         nominal_feasible=report['feasible'],hits=report["hits"],physics_steps=0,motion_authorized=False,
         exposure_calls=0,robot_output=False)
    if hit is not None:
        tick,k=hit
        point=witness['point']
        def distances(q,pad):
            vals=[]
            for i in range(len(q)-1):
                ends=q[i:i+2,k]
                lower=max(float(g._axis_gap(ends,point[None])[0]),float(ref(k,ends,point)))
                vals.append(lower-pad[i,k])
            return dict(minimum_mm=1000*min(vals),at=int(np.argmin(vals)))
        slot=ws.groups['right','hand'][k]
        geom=ws.geom_ids[slot]
        name=ws.ik.m.body(int(ws.ik.m.geom_bodyid[geom])).name
        data.update(point=point.tolist(),body=name,estimate=distances(path,err),
                   replanned=distances(real,item['margin']))
        # Same rigid wrist samples. Vary only the digit posture, with an
        # explicit encoder opening before the first commanded pose.
        from rsi_oven2.entry_geometry import HandCloud
        model=HandCloud(engine.hands["right"],ws)
        for attr in ("encoder_rad","command_rad"):
            first=model.world(hand,source=attr)
            local=first-h[:3,3]
            moved=np.einsum("ijk,abk->iabj",spin.as_matrix(),local)+centers[:,None,None]
            trajectory=np.concatenate((start[None],moved))
            bound=np.maximum(g._arc_margin(trajectory),
                 (np.r_[0.,rate]**2)[:,None]*np.linalg.norm(local,axis=-1).max(1)/8.)+.00001
            prevent=g.depth_hit(trajectory,ws.tree,margin=bound,refine=True,mesh_gap=ref)
            data[attr]=dict(blocked=prevent is not None,comparison=distances(trajectory,bound),
                      predicted_final_delta_mm=1000*float(np.max(np.linalg.norm(real[-1]-trajectory[-1],axis=2))))
    return dict(data,elapsed_s=monotonic()-t)

def remaining(root,allow,oven):return run(root,allow,oven,variant=True)
