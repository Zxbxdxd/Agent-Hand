"""One new, explicitly selected 3.0 simulation with a read-only observer. No model or recovery.

Only run as a child of scripts/rsi_experiment.py hand v2. The stock isolated
OneCode host owns all gates, GPU lease, camera, controller, timing and judge.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from lab import oven_trial, trial
from lab.oven_audit import archived
from rsi3_harness import sim_log

HOME = trial.HOME
HERE = HOME/"agent_hand_v2"
DEST = trial.ROOT/"data/validation/agenthand-v2-20261227/simulation"
STOP_UTC = 1798409383  # 2026-12-27 22:09:43 UTC
SLOT, SEED = "m8202", 17203
RUN = "r3-"+SLOT+"-"+str(SEED)
REQUIRE = trial.require
AUTHORITY = dict(date="2026-12-27", instruction="我给你8个小时，开发这版本agent hand，"
    "能开发出来更好，开发不出来就自动停止。然后实验资源可以用A4的空闲gpu，实验优先在远端完成，注意本地磁盘占用",
    work="AgentHand V2 只读计算旁路。A4 空闲设备的右手提杯阶段单次开发仿真，原始程序与判据，禁止模型、恢复和真机。",
    slot=SLOT, seed=SEED, expires_utc=STOP_UTC, output="A4-project", robot_output=False,
    model_api=False, automatic_dispatch=False, permission_to_change_baseline=False)


def snapshot():
    return {p.name: trial.sha(p) for p in sorted(HERE.glob("*.py"))}


def compatible():
    REQUIRE(sys.dont_write_bytecode and __debug__ and Path.cwd() == trial.ROOT, "use unified entry")
    REQUIRE(os.environ.get("RSI_SCENE_TRUTH") == "0" and not os.environ.get("RSI_EXPERIMENT_SCOPE"),
            "expected fresh session")
    REQUIRE(trial.read(trial.POLICY)["experiments_paused"] is True and not (HOME/"stop").exists()
            and not (HERE/"stop").exists() and not (HOME/"runs"/(RUN+".stop")).exists(),
            "check original pause and slot gates")
    REQUIRE(time.time()+7200 < STOP_UTC, "insufficient time for a bounded trial and teardown")
    REQUIRE(not (DEST/RUN).exists() and not (HOME/"runs"/RUN).exists(), "slot retired")
    REQUIRE("rsi_code" not in sys.modules, "private Harness must initialize first")
    os.environ["RSI3_OVEN_ARCHIVE"] = "A4-project"
    os.environ["RSI3_OVEN_PHASE"] = "right_lift_hold"
    manifest = dict(AUTHORITY, modules=snapshot(), observer_host=trial.sha(Path(__file__)))
    # The host records the current one-shot authority.
    trial.REQUEST = manifest
    oven_trial.OVEN_REQUEST = dict(scope=RUN, source_authority_sha256=trial.data_hash(
        json.dumps(manifest,sort_keys=True).encode()))


class JournalWithEvidence(sim_log.SimulationLog):
    def __init__(self, binding, folder):
        super().__init__(binding, folder)
        from agent_hand_v2.shadow import Observer
        from agent_hand_v2.review.baseline import ALLOW, INVENTORY, SOLVER
        release = trial.read(folder/"release.json")
        REQUIRE(release["runtime"] == INVENTORY == trial.sha(ALLOW/"inventory.json")
                and trial.sha(ALLOW/"runtime/rsi_agent_hand/provider.py") == SOLVER, "different solver")
        manifest = trial.read(folder/"scope-open.json")["scoped_authorizations"][0]["source_authority"]
        REQUIRE(binding["simulation_request"]["source_authority_sha256"] ==
                trial.data_hash(json.dumps(manifest,sort_keys=True).encode()) and
                manifest["modules"] == snapshot(), "observer identity")
        self.observer = Observer(binding["run"], binding["program"], binding["tool_contract"], SOLVER,
                                 release["models"]["putin_oven2"],
                                 {s: trial.read(ALLOW/"hands"/s/"profile.json")["model_sha256"]
                                  for s in ("left", "right")})
        self.log = folder/"agent-hand-v2.jsonl"
        REQUIRE(not self.log.exists(), "duplicate observer")
        for name, pin in manifest["modules"].items():
            target = folder/("v2-"+name)
            shutil.copyfile(HERE/name, target)
            REQUIRE(trial.sha(target) == pin, "observer changed")
        shutil.copyfile(Path(__file__), folder/"v2-shadow-host.py")

    def observe(self, seq, name, args, reply, prior, now, wall_s, *, context=None):
        original = super().observe(seq, name, args, reply, prior, now, wall_s, context=context)
        # Deliberately omit every V2 result from the original task program.
        available = min(100., max(0., context["remaining_s"]*1000))
        entry = self.observer.observe(seq, name, args, reply, prior, now, available)
        with self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n")
        return original


def idle(ssh):
    """Read one bounded utilization trace before opening a scope. Never queue a run on a busy card."""
    import shlex
    # The provider independently takes the original exclusive lease and
    # rechecks GPU UUID, running clients and capacity twice after this snapshot.
    probe = """import json,subprocess,time
def info(*args):
    return subprocess.check_output(["nvidia-smi","-i","7",*args,"--format=csv,noheader,nounits"],
                                   text=True,timeout=5).strip()
record = []
for _ in range(120):
    apps = info("--query-compute-apps=pid")
    uuid, free, util = info("--query-gpu=uuid,memory.free,utilization.gpu").split(",")
    record.append([uuid,int(free),int(util),bool(apps)])
    if apps or int(free)<14336 or (len(record)>=2 and not any(r[2] for r in record[-2:])):
        break
    time.sleep(1)
print(json.dumps(record))
"""
    cmd = "cd /shared/zxb-1/runtime/rsi-code/checks && exec python3 -ISB -c "+shlex.quote(probe)
    rows = json.loads(subprocess.check_output([*ssh, cmd], timeout=235, text=True))
    print("GPU_PREFLIGHT", json.dumps(rows), flush=True)
    REQUIRE(len(rows)>=2 and all(uid == trial.DEVICE["uuid"] and free>=14336 and not apps
            for uid,free,util,apps in rows) and not any(r[2] for r in rows[-2:]),
            "A4 GPU 7 busy or unexpected identity, no dispatch")


def preflight(args):
    binding, inventory, release, _ = oven_trial.plan(args)
    data = dict(binding, inventory=inventory, release=release, observation_sources={
        k:(HOME/"rsi3_harness"/Path(k).name).read_text(encoding="utf-8") for k in oven_trial.OBSERVATIONS})
    size = len((json.dumps(data)+"\n").encode())
    REQUIRE(size <= 131072, "provider startup packet too large: "+str(size))
    return binding, size


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a4-shadow-run")
    p.add_argument("--a4-shadow-plan", action="store_true")
    options = p.parse_args()
    REQUIRE(bool(options.a4_shadow_run) != options.a4_shadow_plan, "select one command")
    compatible()
    os.umask(0o077)
    args = SimpleNamespace(mode="plan" if options.a4_shadow_plan else "run",
                           slot=SLOT, seed=SEED, version=options.a4_shadow_run)
    if options.a4_shadow_plan:
        binding, size = preflight(args)
        print(json.dumps(dict(binding,estimated_input_bytes=size), ensure_ascii=False, indent=2))
        return 0
    signal.signal(signal.SIGTERM, trial.terminate)
    root = Path(tempfile.mkdtemp(prefix="rsi3-"+SLOT+"-", dir=trial.RESEARCH))
    try:
        pins = trial.runtime(root/"host", trial.TASKS["m"])
        from rsi_code.disk_budget import reserve
        from rsi_chair_mobile.launch import SSH
        binding, size = preflight(args)
        REQUIRE(binding["program"] == args.version and binding["attempts"] == 1 and
                binding["development_stage"]["goal"] == "right_lift_hold" and
                binding["archive"] == "A4-project" and not any(binding[k] for k in
                ("model", "model_api", "automatic_dispatch", "robot_output", "restore",
                 "frozen_validation", "scene_truth")), "not an admitted shadow run")
        idle(SSH)
        REQUIRE(time.time()+7200 < STOP_UTC and not (HERE/"stop").exists()
                and not (trial.HOME/"stop").exists(), "stopped during admission")
        # Only this process gets the journal subclass. No source files in lab/ or rsi3_harness/ change.
        oven_trial.sim_log = SimpleNamespace(SimulationLog=JournalWithEvidence,
            contract=sim_log.contract, snapshot=sim_log.snapshot, budget_context=sim_log.budget_context)
        with reserve(DEST, scratch=8*2**20):
            ret = oven_trial.run(args, root/"host", pins)
            folder = root/"journal"/RUN
            check = archived(folder)
            REQUIRE(sum(p.stat().st_size for p in folder.iterdir()) < 8*2**20, "index volume")
            DEST.mkdir(parents=True, exist_ok=True)
            shutil.copytree(folder, DEST/RUN)
            REQUIRE(archived(DEST/RUN) == check, "index verification")
            print("CLOSED", json.dumps(check, ensure_ascii=False, sort_keys=True), flush=True)
    except BaseException:
        if (root/"journal").exists() and any((root/"journal").iterdir()):
            print("Evidence retained for review", root, flush=True)
        else:
            shutil.rmtree(root)
        raise
    shutil.rmtree(root)
    return ret


if __name__ == "__main__":
    sys.exit(main())
