"""Bounded A4 offline review via the existing project SSH interface. No experiment dispatch."""
import base64
import hashlib
import json
import shlex
import subprocess
import zlib

from ..common import check, fingerprint
from .baseline import ROOT, T, V, audit, read
from .history import FILES, receipts

CHECKS = "/shared/zxb-1/runtime/rsi-code/checks"
REMOTE = r'''
import base64,hashlib,json,os,shutil,subprocess,sys,tempfile,time,zlib
from pathlib import Path
def verify(good, tag):
    if not good:
        raise RuntimeError(tag)
base=Path('/shared/zxb-1/runtime/rsi-code/checks')
verify(base.resolve()==base and Path.cwd()==base and shutil.disk_usage(base).free>=42*2**30,'project admission')
data=sys.stdin.buffer.read(12*2**20+1)
verify(len(data)<=12*2**20 and hashlib.sha256(data).hexdigest()==sys.argv[1],'transfer identity')
files=json.loads(zlib.decompress(data))
os.umask(0o077)
with tempfile.TemporaryDirectory(dir=base,prefix='.agenthand-v2-review-') as d:
    home=Path(d)
    total=0
    for name,enc in files.items():
        p=home/name
        verify(p.resolve()==p and home in p.parents and p.suffix in ('.json','.py','.npz','.gz','.xml','.stl','.obj','.STL'),'unexpected input')
        buf=base64.b64decode(enc,validate=True)
        total+=len(buf)
        verify(total<=48*2**20,'archive size')
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('xb') as f:f.write(buf)
    env=dict(PATH=os.environ['PATH'],TMPDIR=d,HOME=d,XDG_CACHE_HOME=d,MPLCONFIGDIR=d,
             PYTHONPATH=d,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='',
             MUJOCO_GL='disable',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1',RSI_SCENE_TRUTH='0')
    python=base.parent/'owned-scenes/venv/bin/python'
    verify(python.resolve().is_relative_to(base.parent) or str(python.resolve()).startswith('/usr/'),'unexpected python')
    out=subprocess.run(['nice','-n','12',str(python),'-B','-m','agent_hand_v2.review.remote_job',sys.argv[2]],
                         cwd=d,env=env,stdout=subprocess.PIPE,timeout=300,check=True)
    verify(len(out.stdout)<=2*2**20,'oversize receipt')
    result=json.loads(out.stdout)
print(json.dumps(dict(result=result,input_bytes=len(data),source_sha256=sys.argv[1],scratch_removed=not home.exists())))
'''


def inputs(mode="solver"):
    base = audit()["packages"]
    out = []
    selectors = [("oven2-25w", 13, "paired_view")]
    if mode == "door":
        selectors.append(("oven2-25w", 161, "second_door_view"))
    else:
        selectors.extend([("lift-83", 8, "cup_view"), ("g0001", 3, "grip_view")])
    for name, i, label in selectors:
        rows = receipts(FILES[name])
        observation = rows[i-1]["output"]["observation"]
        v = observation["vision"]
        public = {k: v[k] for k in ("source", "calibration", "registered", "stale", "frame_id",
                  "frame_time_s", "invalidated", "registered_pose", "registration_frames") if k in v}
        check(not v["stale"], "current_registration")
        if name == "g0001":
            options = [dict(object_id="chair_upper", side=s, object_region="backrest_top",
                            grasp_type="power_wrap", intent="grasp_and_push",
                            contact_intent=dict(role="push", loads=["push"],
                                               reserve_for="right" if s == "left" else "left"),
                            grip_reference=dict(frame="object", palm_normal=[0., -1., 0.],
                                                wrist_to_knuckles=[0., 0., 1.]), seed=0,
                            budget=dict(starts=10, iterations=46, max_candidates=6, timeout_ms=16000))
                       for s in ("left", "right")]
        else:
            options = [dict(object_id="cup", side="right", object_region="body", grasp_type=kind,
                            intent="grasp") for kind in ("power_wrap", "tripod", "tip_pinch")]
            if name == "lift-83":
                actual = rows[9]["args"]
                check(actual["observation_id"] == v["frame_id"], "actual_request")
                options.append(dict(actual, intent="grasp"))
            else:
                options += [dict(object_id="door", side="left", object_region="vertical_handle",
                                 grasp_type=kind, intent="pull") for kind in ("hook", "tripod", "tip_pinch")]
            for opt in options:
                opt["budget"] = dict(starts=12, iterations=42, max_candidates=5, timeout_ms=10000)
        if name == "g0001":
            program, tool, scene = [base[name][k] for k in ("program", "tool_contract", "model")]
        elif name == "lift-83":
            rec = read(FILES[name].parent/"binding.json")
            program = rec["program"]
            tool, scene = base["lift_oven"]["tool_contract"], base["lift_oven"]["model"]
        else:
            # Historical receipt, not a claim that today's OneCode made this call.
            program = None
            tool, scene = base["putin_oven2"]["tool_contract"], base["putin_oven2"]["model"]
        out.append(dict(name=label, source=name, sequence=i, receipt=fingerprint(FILES[name]),
                   program=program, tools=tool, scene=scene,
                   observation=dict(vision=public, robot=observation["robot"]), options=options))
    return out


def package(mode, ticket=None):
    files = {}
    def add(name, data):
        check(name not in files, "duplicate_asset")
        files[name] = base64.b64encode(data).decode()
    for p in sorted([*V.glob("*.py"), *V.glob("review/*.py")]):
        add(str(p.relative_to(T)), p.read_bytes())
    for name in ("__init__", "contracts", "disk_budget"):
        add("rsi_code/"+name+".py", (ROOT/"src/rsi_code"/(name+".py")).read_bytes())
    for name in ("__init__", "diagnostics", "contact", "entry_rank", "feedback", "outcome",
                 "track_review", "visibility", "arm_clearance_hint"):
        add("rsi3_harness/"+name+".py", (T/"rsi3_harness"/(name+".py")).read_bytes())
    if mode in ("origins","anchor"):
        from .recorded_scene import package_frame
        from .disagreement import FOLDER, inputs as origin_data
        from .arm_review import pack_assets
        current = origin_data()
        package_frame(add, FOLDER)
        add("fresh.json",json.dumps(current,allow_nan=False).encode())
        pack_assets(add,current["observation"]["robot"])
    if mode in ("depth","posture","withdraw","wrist"):
        from .recorded_scene import package_frame
        package_frame(add)
    if mode == "batch":
        from .fresh import FOLDER
        from .results import remote
        manifest = read(FOLDER/"binding.json")
        meta=dict(program=manifest["program"],tools=manifest["tool_contract"],
                  feedback=manifest["feedback_policy"]["source_sha256"],
                  scene=read(FOLDER/"release.json")["models"]["putin_oven2"],
                  state=json.loads((FOLDER/"diagnostics.jsonl").read_text().splitlines()[12])["state_version"],
                  requests=[d["request"] for d in remote("fresh")["limited_replan"]])
        add("batch.json",json.dumps(meta,allow_nan=False).encode())
    if mode in ("fresh","reach","routes","depth","posture","withdraw","wrist","batch"):
        from .fresh import input_data
        add("fresh.json", json.dumps(input_data(), allow_nan=False).encode())
    elif mode in ("origins","anchor"):
        pass
    elif mode == "metrology":
        add("metrology-admission.json", json.dumps(ticket,allow_nan=False).encode())
    else:
        add("public-inputs.json", json.dumps(inputs(mode), allow_nan=False).encode())
    add("robot-only.json", (T/"analysis/resumed-20261227/robot-only.json").read_bytes())
    add("oven-static-axes.json", (T/"examples/oven-static-axes.json").read_bytes())
    if mode in ("arms","fresh","reach","routes","depth","posture","withdraw","wrist"):
        from .arm_review import pack_assets
        pack_assets(add, input_data()["observation"]["robot"] if mode in ("fresh","reach","routes","depth","posture","withdraw","wrist") else None)
    if mode in ("benchmark", "revisions", "v2-revisions"):
        for p in sorted(V.glob("tests/*.py")):
            add(str(p.relative_to(T)), p.read_bytes())
    return zlib.compress(json.dumps(files, sort_keys=True).encode(), 3)


def run(mode, *, ticket=None):
    from rsi_chair_mobile.launch import SSH
    if mode == "metrology":
        from rsi_code.experiment_control import require_experiments_enabled, POLICY_PATH
        import os
        require_experiments_enabled()
        check(ticket["authority"] in read(POLICY_PATH)["scoped_authorizations"] and
              os.environ["RSI_EXPERIMENT_SCOPE"] == ticket["authority"]["scope"], "scope")
    else:
        check(mode in ("solver", "benchmark", "arms", "revisions", "v2-revisions", "door", "fresh", "reach", "routes", "depth", "posture", "withdraw", "wrist", "batch", "origins", "anchor"), "offline_mode")
    data = package(mode, ticket)
    sha = hashlib.sha256(data).hexdigest()
    check(len(data) < 12*2**20, "transfer_size")
    command = "set -eu; cd "+CHECKS+" && exec "+shlex.join(["python3", "-ISB", "-c", REMOTE, sha, mode])
    out = subprocess.run([*SSH, command], input=data, stdout=subprocess.PIPE, timeout=345, check=True)
    result = json.loads(out.stdout)
    check(result["scratch_removed"] and result["source_sha256"] == sha, "remote_receipt")
    return result
