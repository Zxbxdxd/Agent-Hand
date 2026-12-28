"""One authorized and deadline-bounded A4 CPU-only Revo2 experiment through the unified CLI."""
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile
import time

from lab import trial

V = trial.HOME/"agent_hand_v2"
D = trial.ROOT/"data/validation/agenthand-v2-20261227"
NAME = "hand-v2-encoders-20261227"
EXPIRES = 1798409383


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--a4-metrology-plan", action="store_true")
    group.add_argument("--a4-metrology-run")
    parser.add_argument("--terminal-window", action="store_true")
    args = parser.parse_args()
    trial.require(sys.dont_write_bytecode and os.environ.get("RSI_SCENE_TRUTH") == "0" and
                  not os.environ.get("RSI_EXPERIMENT_SCOPE") and not (V/"stop").exists()
                  and not (trial.HOME/"stop").exists(), "simulation gate")
    if args.a4_metrology_plan:
        from .bench_protocol import DESIGN, PIN
        if args.terminal_window:
            from .edge_bench import plan
            DESIGN, PIN = plan()
        print(json.dumps(dict(sha256=PIN, design=DESIGN), indent=2))
        return 0
    trial.require(time.time()+360 < EXPIRES and "rsi_code" not in sys.modules, "deadline or host")
    os.umask(0o077)
    trial.REQUEST = dict(date="2026-12-27", work="八小时 AgentHand V2 开发与 A4 实验。"
                         "独立无负载及单指受阻对照，仅仿真，原 Revo2 六轴控制，无全身、无真机。",
                         expires_utc=EXPIRES, robot_output=False, model_api=False)
    with tempfile.TemporaryDirectory(prefix="hand-v2-metrology-", dir=trial.RESEARCH) as tmp:
        host = Path(tmp)/"host"
        trial.runtime(host, "revo2_obstruction")
        from .bench_protocol import DESIGN, PIN
        from .a4 import run
        from rsi_code.disk_budget import reserve
        from rsi_code.experiment_control import POLICY_PATH
        name = NAME
        extra = {}
        if args.terminal_window:
            from .edge_bench import NAME as name, PARENT, plan
            DESIGN, PIN = plan()
            extra = dict(profiles=trial.read(PARENT)["result"]["profiles"], protocol_document=DESIGN)
        trial.require(args.a4_metrology_run == PIN, "predeclared study digest mismatch")
        binding = dict(run=name, task="revo2_obstruction", server="A4", gpu=None, simulation_only=True,
                       model_api=False, robot_output=False, automatic_dispatch=False, attempts=1,
                       protocol=PIN, restore=False, scene_truth=False, native_control_changes=False,
                       files={str(p.relative_to(V)): trial.sha(p)
                              for p in [*V.glob("*.py"), *V.glob("review/*.py")]})
        with reserve(trial.RESEARCH), reserve(D, scratch=2*2**20):
            folder = D/name
            folder.mkdir(mode=0o700)
            trial.save(folder/"protocol.json", dict(sha256=PIN, design=DESIGN))
            with trial.scope(host, binding, folder) as authorize:
                authorize()
                config = trial.read(POLICY_PATH)["scoped_authorizations"][0]
                answer = run("metrology", ticket=dict(protocol=PIN, authority=config, **extra))
                trial.save(folder/"result.json", answer)
                authorize()
            trial.require(not trial.read(folder/"scope-closed.json")["scoped_authorizations"][0]["enabled"],
                          "scope not closed")
            print(json.dumps(dict(protocol=PIN, scope_closed=True, scratch_removed=answer["scratch_removed"],
                                  result=str(folder/"result.json"),
                                  counts=answer["result"]["independent_contact_scoring"]["counts"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
