"""Evaluation transport only. Never admit control operations through this channel."""
import hashlib
import json
import os
from pathlib import Path

from .common import digest, file_hash, require, seal
from .release import provider_name


def assets(rt,config):
    """Bind runtime, all sensor and collision inputs, control policies, and robot configuration."""
    rt=Path(rt).resolve()
    root=rt.parents[2]
    source=root/"worker/source"
    release=source/"skill-manifest.json"
    index=root/(rt.name+"-assets.json")
    proof=json.loads(index.read_bytes())
    require(provider_name(config)==provider_name(json.loads(release.read_bytes())) and
        str(rt)==proof["runtime"]==config["sonic"]["runtime"] and
        str(source)==config["sonic"]["code_root"] and
        proof["source_release"]==file_hash(release)==config["shared_skill_release_sha256"],
        "unbound_runtime","source_mismatch")
    launcher="scripts/shared_r8_gpu6_worker.py"
    require(file_hash(root/"rpc-launcher"/launcher)==file_hash(source/launcher),
            "alternate_launcher","source_mismatch")
    actual={}
    for file in sorted(rt.rglob("*")):
        require(not file.is_symlink(),"runtime_symlink","source_mismatch")
        if file.is_file():actual[file.relative_to(rt).as_posix()]=file_hash(file)
    if "model.delta" in actual:
        from .model_store import validate
        require("model.mjb" not in actual and proof.get("virtual_files")=={"model.mjb":"model.delta"},
            "unexpected_scene_dictionary","source_mismatch")
        actual["model.mjb"]=validate(rt,config["model_sha256"])
    require(actual==proof["files"] and actual["model.mjb"]==config["model_sha256"],
          "runtime_file_or_digest","source_mismatch")
    return file_hash(index)


def record(output,request,line,start,session):
    """Persist the exact business response BEFORE socket delivery. Never re-run on timeout."""
    folder=Path(output).parent/"rpc-evidence"
    folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    reply=json.loads(line)
    op=request["operation"]
    identity=dict(request_id=request["request_id"],operation=op,name=request.get("name"),
             epoch=reply["epoch"],worker_id=reply["worker_id"],start_s=start,
             end_s=float(session.data.time) if session is not None else None,
             request_sha256=digest(request),response_sha256=hashlib.sha256(line.encode()).hexdigest())
    if op in ("skill","restore") and request.get("request_id"):
        # Never use a client-controlled ID as a filename.
        seal(folder/(identity["request_sha256"]+".response"),line.encode())
    with (folder/"ledger.jsonl").open("ab") as f:
        f.write(json.dumps(identity,allow_nan=False,sort_keys=True).encode()+b"\n")
        f.flush()
        if op in ("skill","restore","close"):os.fsync(f.fileno())
