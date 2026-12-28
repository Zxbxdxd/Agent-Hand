"""One explicit A4 offline CAD computation. Signed source and measured public inputs only."""
import base64
from pathlib import Path
import hashlib
import json
import shlex
import subprocess
import zlib
import time

from . import DEADLINE

ROOT = Path(__file__).resolve().parents[3]
T = Path(__file__).resolve().parents[1]
E = ROOT/"data/validation/agenthand-rc2-20261228"
V = T/"agent_hand_v2"


def read(path):
    return json.loads(path.read_bytes())


def run(mode,variant=None,view=None):
    from agent_hand_v2.review.a4 import REMOTE, CHECKS, package
    from rsi_chair_mobile.launch import SSH
    from agent_hand_v2.common import check
    check(time.time()+350<DEADLINE, "offline time limit")
    files=json.loads(zlib.decompress(package("origins")))
    def add(path,blob):
        check(path not in files, "duplicate asset")
        files[path]=base64.b64encode(blob).decode()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        add("hand_consistency/"+p.name,p.read_bytes())
    add("lab/robot_declarations.py",(T/"lab/robot_declarations.py").read_bytes())
    from agent_hand_v2.review.disagreement import FOLDER
    from agent_hand_v2.review.history import receipts
    rows=receipts(FOLDER/"tools.json.gz")
    prev=receipts(FOLDER.parent/"r3-m8202-17203/tools.json.gz")
    add("extra.json",json.dumps(dict(initial=rows[0]["output"]["observation"]["robot"],
        before=prev[0]["output"]["observation"]["robot"],
        earlier=[dict(robot=prev[i-1]["output"]["observation"]["robot"],segments=r["args"]["segments"],
                   left=r["output"].get("goals",{}).get("left"))
            for i,r in enumerate(prev) if r["skill"]=="preview_bimanual" and i>=13],
        worktop=prev[11]["output"]["worktop"]),allow_nan=False).encode())
    if variant:
        from .sensors import prepare
        from lab.oven_audit import archived
        import re
        check(re.fullmatch(r"h[0-9]{2}",variant) and type(view) is int and 1<=view<=24,"explicit frame required")
        profile=read(Path(__file__).parent/"variants"/variant/"profile.json")
        folder=E/"experiments"/("r3-"+profile["slot"]+"-"+str(profile["seed"]))
        data=prepare(folder,view,reference_only=(mode=="study-stanceindex"))
        add("sensor-input.json",json.dumps(data,allow_nan=False).encode())
    blob=zlib.compress(json.dumps(files,sort_keys=True).encode(),3)
    pin=hashlib.sha256(blob).hexdigest()
    check(len(blob)<12*2**20,"package too large")
    script=REMOTE.replace("agent_hand_v2.review.remote_job","hand_consistency.geometry")
    cmd="set -eu; cd "+CHECKS+" && exec "+shlex.join(["python3","-ISB","-c",script,pin,mode])
    r=subprocess.run([*SSH,cmd],input=blob,stdout=subprocess.PIPE,timeout=345,check=True)
    receipt=json.loads(r.stdout)
    check(receipt["scratch_removed"] and receipt["source_sha256"]==pin,"remote verification")
    return receipt
