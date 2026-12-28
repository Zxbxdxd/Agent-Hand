"""A measured-frame diagnostic of the selected recorded approach.

Inspect only the exact candidate in a sealed and closed RPC. Check its
canonical encoding, recompute its digest, and verify that a disposable
serializer gives byte-identical output. There is no actor or admission.
"""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from agent_hand_v2.common import check,pose,rigid,Budget
from agent_hand_v2.review.solver import scene_for,arms
from agent_hand_v2.review.baseline import SOLVER,read
from agent_hand_v2.synthesis import ReachProvider
from agent_hand_v2.review.recorded_scene import assess
from .sensors import bind
from .yaw_family import variations


def original(allow,ident,reference,engine,scene,q):
    import tarfile,json,hashlib,re
    from agent_hand_v2.common import fingerprint
    from rsi_agent_hand.catalog import canonical,validate,digest
    check(re.fullmatch("agent_hand-[a-f0-9]{64}",reference),"invalid ID")
    file=allow.parent/"rsi3-oven-evidence-20261227"/(ident["run"]+".tar.gz")
    check(file.resolve()==file and fingerprint(file)==ident["archive_sha256"],"source changed")
    key="job/receipt/candidates/reach-candidates/"+reference+".json"
    with tarfile.open(file,"r:gz") as archive:
        check(json.load(archive.extractfile("scope-closed.json"))["scoped_authorizations"][0]["enabled"] is False,
                 "only closed archived data")
        m=archive.getmember(key)
        check(m.isfile() and m.size<=262144,"candidate too large")
        data=archive.extractfile(m).read()
    c=json.loads(data)
    raw=c["candidate"]
    check(raw["id"]==reference and raw["provider"]=="agent_hand" and
          raw["request_sha256"]==digest(q) and reference=="agent_hand-"+digest({k:v for k,v in raw.items() if k!="id"})
          and data==canonical(dict(request=q,candidate=raw)),"candidate or request digest mismatch")
    check(raw["binding"]==scene.binding,"bound registration mismatch")
    validate(raw,engine.hands["right"].profile)
    # Re-serialize to the local, temporary review archive. No live archive is
    # written, no payload/pose is edited and no permitted execution branch exists.
    stored_keys={"schema","provider","version","side","binding","units","profile_sha256","model_sha256",
                  "seed","budget","request_sha256","id"}
    regenerated=engine.archive.store(q,scene.binding,{k:v for k,v in raw.items() if k not in stored_keys})
    check(data==canonical(dict(request=q,candidate=regenerated)),"non-identical serialization")
    return regenerated


def solve(root,allow,oven):
    screen,data,counts,provider,upper,fore,initial=bind(root,allow,oven)
    query=next(x for x in data["calls"] if x["skill"]=="generate_grasps")
    attempts=[x for x in data["calls"] if x["skill"]=="preview_bimanual" and
              any(z.get("right",{}).get("candidate")for z in x["args"]["segments"])]
    check(attempts,"no preview")
    approval=attempts[0]
    chosen=approval["args"]["segments"][-1]["right"]["candidate"]
    query=next(x for x in data["calls"] if x["skill"]=="generate_grasps" and chosen in x["offers"]
                 and x["sequence"]<approval["sequence"])
    obs=data["observation"]
    base=pose(query["robot"]["base_T"])
    h=query["robot"]["hands"]["right"]
    palm=pose(h["fk"])
    mount=np.linalg.inv(pose(h["wrist_fk"]))@palm
    request=dict(query["args"],intent='grasp',budget=dict(max_candidates=5,iterations=42,starts=12,timeout_ms=10000))
    scene,q=scene_for(provider,dict(obs,robot=query["robot"]),request,initial,allow,oven,patch=data["patch"])
    engine=ReachProvider(provider,root/"nominal",solver_sha256=SOLVER)
    candidate=original(allow,data["identity"],chosen,engine,scene,q)
    check(engine.verify(candidate,scene.binding,request=q)["status"]=="verified","unverified local fit")
    screen.robot=state=deepcopy(approval["robot"])
    snap=approval["assessed"]
    state.update(q_rad=snap["q"],base_T=snap["base"],time_s=snap["time_s"])
    for key,hand in state["hands"].items():
        hand.update(fk=snap["fk"][key],wrist_fk=snap["wrist_fk"][key],encoder_rad=snap["finger_read"][key])
        mount=pose(snap["mounts"][key])
        check(np.allclose(mount,screen.mounts[key],atol=1.e-6,rtol=0.),"inconsistent wrist mounting")
        screen.mounts[key]=mount
    shoulder=arms(dict(robot=state),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))
    left=approval["idle_left"]
    origins={s:pose(t) for s,t in snap["held_goals"].items()}
    check(np.allclose(rigid(left["xyz"],left["xyzw"]),origins["left"],atol=1.e-8,rtol=0.),"goal disagreement")
    action=deepcopy(approval["args"]["segments"])
    for segment in action:
        side=segment.get("right")
        if side and side.get("candidate"):
            check(side["candidate"]==chosen,"mixed candidate")
            side["candidate"]=candidate["id"]
    note=dict(frame=counts,original_id=chosen,evaluated_id=candidate["id"],matched_id=candidate["id"]==chosen,
              current_approval=False,motion_authorized=False,physics_steps=0,original_sequence=approval["sequence"])
    note["expected_samples"]=snap["samples"]
    note["expected_trajectory"]=snap["trajectory"]
    from .precheck import sha
    plan=screen.planner.plan
    def record(*a,**kw):
        parts=plan(*a,**kw)
        note["observed_samples"]=[len(s[5]) for s in parts]
        note["observed_trajectory"]=[sha(s[5]) for s in parts]
        note["same_trajectory"]=note["expected_trajectory"]==note["observed_trajectory"]
        return parts
    screen.planner.plan=record
    def evaluate(rows, *, robot=state):
        screen.robot=robot
        return assess(screen,rows,engine,candidate,shoulder,upper,fore,origins=origins)
    return screen,data,note,engine,candidate,action,evaluate


def traces(screen,records):
    from rsi_oven2 import palm_geometry as geom
    ws=screen.p.workspace
    original=ws.check
    def monitor(report,segment,side,link,boxes,objects,**kw):
        n=len(report["hits"])
        original(report,segment,side,link,boxes,objects,**kw)
        ctx=ws.active_review
        memory=ctx["knots"][segment-1]
        if memory is None:raise ValueError("missing actual planner knots")
        states=np.vstack([ws.start,*memory]) if segment==1 else np.stack(memory)
        check(len(states)==len(boxes),"unpaired nominal sweep")
        extra=kw["pivot_margin"]
        pad=np.maximum(geom._arc_margin(boxes),extra)
        if kw.get("finger_margin") is not None:
            pad=np.maximum(pad,kw["finger_margin"]())
        records.append(dict(side=side,link=link,segment=segment,boxes=boxes,states=states,
                      pivot=extra,margin=pad,contact=kw.get("contact"),hits=report["hits"][n:]))
    ws.check=monitor


def overlay(root,allow,oven,*,lens=False):
    import json
    screen,d,note,engine,raw,action,evaluate=solve(root,allow,oven)
    from .sweep_review import Workspace,array_hash
    if lens:
        from .precise_view import Workspace
    p=screen.p
    p.out=root
    p.commands=[]
    baseline=evaluate(action)
    # Same measured pose and native scene snapshot; only a copy of the
    # observation workspace is used for the supplementary proofs.
    original_ws=p.workspace
    new_ws=Workspace(screen.planner.k)
    new_ws.__dict__.update(original_ws.__dict__)
    p.workspace=new_ws
    extended=evaluate(action)
    snapshots=[json.loads(line) for line in (root/"sweep-certificate.jsonl").read_text().splitlines()]
    x=snapshots[-1]
    with np.load(root/x["file"],allow_pickle=False) as dep:
        check(all(array_hash(dep[k])==meta["sha256"] for k,meta in x["arrays"].items()),"trace")
    return dict(note,base=baseline,certified=extended,trace=x)


def run(root,allow,oven):
    screen,d,note,engine,raw,action,evaluate=solve(root,allow,oven)
    from rsi_oven2 import palm_geometry as geom
    from rsi_oven2.forearm_witness import prove
    from rsi_oven2.visibility import exposure_objects
    from .angles import limits
    p=screen.p
    ws=p.workspace
    trace=[]
    traces(screen,trace)
    result=evaluate(action)
    target=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    checks=[]
    for tr in trace:
        group=tr["link"]
        if not ((group=="hand" and tr["side"]=="right") or tr["hits"]):continue
        r={k:tr[k] for k in ("side","link","segment","hits","contact")}
        if group=="forearm":
            try:
                r["separation"]=prove(ws,geom,tr["side"],tr["boxes"],tr["states"],tr["pivot"])
            except Exception as exc:
                r["unresolved"]=str(exc)
        if group=="hand":
            n=len(tr["boxes"])-1
            r["intervals"]=n
            r["rays"]=[]
            for ix in sorted(set([0,1,n//10,n//4,n//2,n*3//4,n-1,n])):
                stats=limits(ws,ws.visibility,tr["boxes"][ix],tr["side"],target)
                r["rays"].append(dict(tick=ix,**stats))
        checks.append(r)
    return dict(note,checked=checks,original_request_preview=result)


def optics(root,allow,oven):return overlay(root,allow,oven,lens=True)
