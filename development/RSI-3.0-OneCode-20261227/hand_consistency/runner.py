"""One explicit simulation, on the original A4 lease. No background dispatch or live output."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from lab import trial
from lab.oven_audit import archived
from . import DEADLINE, VERSION
from . import owner, wiring, build_host

HERE=wiring.HERE
E=trial.ROOT/"data/validation/agenthand-rc2-20261228"
check=trial.require


def eligibility(slot):
    check(sys.dont_write_bytecode and __debug__ and Path.cwd()==trial.ROOT, "unified entry required")
    check(not os.environ.get("RSI_EXPERIMENT_SCOPE") and os.environ.get("RSI_SCENE_TRUTH")=="0","fresh isolated session")
    check(not any(p.exists() for p in (trial.HOME/"stop",HERE/"stop",trial.HOME/"runs"/(slot+".stop"))),"stop marker")
    check(trial.read(trial.POLICY)["experiments_paused"] is True,"project policy changed")
    check(time.time()<DEADLINE-900, "insufficient preflight and teardown window")
    check(not (E/"experiments"/slot).exists() and not (trial.HOME/"runs"/slot).exists(),"slot retired")
    check(build_host.source()==(HERE/"owner.py").read_text(),"different host")
    check("rsi_code" not in sys.modules,"isolated harness must load first")
    os.environ["RSI3_OVEN_ARCHIVE"]="A4-project"
    os.environ["RSI3_OVEN_PHASE"]=wiring.GOAL
    trial.REQUEST=dict(instruction="修复预演与执行前复核，使用 AgentHand V2 做微波炉仿真，从右手抓杯、提起并持稳开始。空闲 A4，2026-12-28 00:27:21 UTC 前停止。",
        scope=slot,expires_utc=DEADLINE,simulation_only=True,robot_output=False,model_api=False,
        automatic_dispatch=False,restore=False)
    owner.OVEN_REQUEST=dict(scope=slot,expires_utc=DEADLINE,source_authority_sha256=trial.data_hash(trial.text(trial.REQUEST).encode()))


def one(options):
    slot=wiring.PROFILE["slot"]
    seed=wiring.PROFILE["seed"]
    run=f"r3-{slot}-{seed}"
    check(8600<int(slot[1:])<8700 and slot[0]=="m" and seed==17203,"development slot range")
    eligibility(run)
    from types import SimpleNamespace
    args=SimpleNamespace(mode="run" if options.command=="run" else "plan",
                         slot=slot,seed=seed,version=options.version)
    if args.mode=="plan":
        from . import assemble
        program=assemble.build()
        binding,inventory,release,program_obj=owner.plan(args)
        packet=wiring.payload(binding,inventory,release)
        check(program==program_obj.version and not binding["robot_output"],"plan")
        print(json.dumps(dict(binding,packet_bytes=len(packet)),indent=2,ensure_ascii=False))
        return 0
    os.umask(0o077)
    signal.signal(signal.SIGTERM,trial.terminate)
    signal.signal(signal.SIGALRM,trial.terminate)
    signal.alarm(max(1,int(DEADLINE-time.time()-120)))
    root=Path(tempfile.mkdtemp(prefix="rsi3-"+slot+"-",dir=trial.RESEARCH))
    try:
        host=root/"host"
        copy_pins=trial.runtime(host,trial.TASKS["m"])
        from rsi_chair_mobile.launch import SSH
        from rsi_code.disk_budget import reserve
        from agent_hand_v2.review.shadow_trial import idle
        from .assemble import pins
        b,inv,release,prg=owner.plan(args)
        check(prg.version==options.version and b["run"]==run and
              b["gpu"]==7 and b["attempts"]==1 and b["archive"]=="A4-project" and b["simulation_only"] and
              b["oven_goal"]==wiring.GOAL and ((wiring.GOAL=="right_lift_hold" and
                b["development_stage"]["goal"]=="right_lift_hold") or
                (wiring.GOAL=="complete_oven" and "development_stage" not in b)) and
              b["review_sources"]==pins()
              and not any(b[k] for k in ("model","model_api","robot_output","automatic_dispatch",
                                "frozen_validation","scene_truth","restore")), "unadmitted profile")
        wiring.payload(b,inv,release)
        with (trial.HOME/"runs/serial.lock").open("rb") as flag:
            fcntl.flock(flag,fcntl.LOCK_SH|fcntl.LOCK_NB)
        idle(SSH)
        check(time.time()<DEADLINE-650 and not (HERE/"stop").exists(), "admission expired")
        with reserve(E,scratch=8*2**20):
            code=owner.run(args,host,copy_pins)
            folder=root/"journal"/run
            audit=archived(folder)
            check(sum(p.stat().st_size for p in folder.iterdir())<8*2**20,"index volume")
            dest=E/"experiments"/run
            shutil.copytree(folder,dest)
            check(archived(dest)==audit,"durable result")
            print("CLOSED",json.dumps(audit,sort_keys=True,ensure_ascii=False),flush=True)
    except BaseException:
        if (root/"journal").exists() and any((root/"journal").iterdir()):
            print("Evidence retained for review",root,flush=True)
        else:
            shutil.rmtree(root)
        raise
    finally:
        signal.alarm(0)
    shutil.rmtree(root)
    return code
