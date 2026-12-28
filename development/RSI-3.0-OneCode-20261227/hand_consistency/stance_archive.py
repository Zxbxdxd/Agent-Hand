"""Reassess the EXACT archive of an empty walk before the first packet, without actuation."""
import hashlib
import io
import json
import re
import tarfile
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation as R

from .aisle import five_at
from .sensors import bind
from agent_hand_v2.common import check,fingerprint


def retrieve(allow,identity,seq,*,candidate=False):
    archive=allow.parent/"rsi3-oven-evidence-20261227"/(identity["run"]+".tar.gz")
    check(archive.resolve()==archive and fingerprint(archive)==identity["archive_sha256"],"changed archive")
    registry=identity["stance_digests"]
    with tarfile.open(archive,"r:gz")as src:
        def blob(short):
            path="job/receipt/"+short
            item=src.getmember(path)
            check(path in registry and item.isfile() and item.size<=2**21,"unapproved record")
            raw=src.extractfile(item).read()
            check(hashlib.sha256(raw).hexdigest()==registry[path],"changed gait summary")
            return raw
        def records(name):
            return [r for r in (json.loads(s) for s in blob(name).splitlines())if r["frame_id"]==identity["frame_id"]]
        prefix="unsent-stance" if candidate else "nominal-stance"
        meta,=records(prefix+".jsonl")
        if candidate:
            row,=records("palm-routes.jsonl")
            result=row["trials"][0]
            check(result["index"]==0 and row["motion_authorized"] is False,"unexpected role")
            proof=result.get("continuous")
            audit={"original":("returned" if proof["clear"] else "declined") if proof else "not_examined",
                        "reference":proof.get("sha256") if proof else None}
        else:audit,=records("stance-hints.jsonl")
        check(not meta["motion_authorized"] and not meta["historical_fk"] and meta["mode"]=="walk"
              and meta["call"]==seq and re.fullmatch(prefix+r"-[0-9]{4}\.npz",meta["file"]),"different submission")
        with np.load(io.BytesIO(blob(meta["file"])),allow_pickle=False)as arr:
            names={"markers","rotations","yaw","initial_boxes"}
            check(set(arr.files)==names,"unexpected envelope")
            store={k:arr[k]for k in names}
        for k,x in store.items():
            check(np.isfinite(x).all() and hashlib.sha256(np.ascontiguousarray(x,dtype="<f8").tobytes()).hexdigest()==meta["sha256"][k],"receipt digest")
        return meta,store,audit


def run(root,allow,oven,*,candidate=False):
    screen,d,counts,*_=bind(root,allow,oven)
    from rsi_oven2.palm_geometry import _pivot_margin
    from rsi_oven2.transit import signature
    p=screen.p
    ws=p.workspace
    meta,raw,outcome=retrieve(allow,d["identity"],d["stance"]["sequence"],candidate=candidate)
    m=raw["markers"]
    axes=raw["rotations"]
    initial=raw["initial_boxes"]
    check(m.shape==(meta["ticks"]+1,5,3) and axes.shape==(len(m),5,3,3) and
          np.max(abs(np.linalg.det(axes)-1.))<1.e-6,"marker shape")
    state=d["stance"]["robot"]
    q,_,_=five_at(screen,state)
    ws.ik.poses(q)
    error=float(1000.*np.max(np.linalg.norm(ws.sample(ws.ik.scratch)-initial,axis=-1)))
    report=ws.report(p)
    for j,side in enumerate(("left","right"),3):
        turn=axes[:,j]@axes[0,j].T
        angles=R.from_matrix(turn[:-1].swapaxes(-1,-2)@turn[1:]).as_rotvec()
        for link in ("hand","forearm","elbow"):
            offsets=initial[ws.groups[side,link]]-m[0,j]
            boxes=np.einsum("tij,nbj->tnbi",turn,offsets)+m[:,None,None,j,:]
            ws.check(report,1,side,link,boxes,p.registrations,pivot_margin=_pivot_margin(offsets,angles),rigid_sweep=True)
    digest=signature(m,axes,raw["yaw"])
    if outcome.get("reference"):check(digest==outcome["reference"],"different body proposal")
    return dict(frame=counts,method="archived_stance_markers",role="unsent" if candidate else "official",signature=digest,
               source_call=meta["call"],ticks=meta["ticks"],measured_boxes_max_mm=error,
               hits=report["hits"][:12],original=outcome["original"],agrees=None if outcome["original"]=="not_examined" else bool((outcome["original"]=="returned")==(
                     report["checked"] and not report["hits"])),motion_authorized=False,physics_steps=0,robot_output=False)


def proposal(root,allow,oven):return run(root,allow,oven,candidate=True)

def inventory(root,allow,oven):
    """Identity-only audit when a calibrated search frame does not name a cup.

    No scene reconstruction or geometry result can come from this method.
    """
    from .transport import read
    d=read(root/"sensor-input.json")
    ident=d["identity"]
    seq=d["stance"]["sequence"]
    meta,raw,original=retrieve(allow,ident,seq)
    n=meta["ticks"]+1
    m,R=raw["markers"],raw["rotations"]
    check(m.shape==(n,5,3) and R.shape==(n,5,3,3) and raw["yaw"].shape==(n,),"missing markers")
    check(np.allclose(np.linalg.det(R),1.,atol=1.e-6,rtol=0.)
          and np.allclose(R@R.swapaxes(-1,-2),np.eye(3),atol=1.e-6,rtol=0.),"non-rigid marker")
    return dict(frame_id=ident["frame_id"],call=seq,measurements="public_marker_index_only",
          hash_verified=True,ticks=meta["ticks"],original=original["original"],scope="identity_only",
          motion_authorized=False,physics_steps=0,robot_output=False,reconstructed_clearance=False)
