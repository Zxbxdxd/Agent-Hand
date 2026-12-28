"""Single, independent OneCode candidate for an empty-hand pregrasp adjustment."""
import sys
from pathlib import Path

from . import owner
from ..review import shadow_trial as host

HERE = Path(__file__).resolve().parent
VERSION = "8ff2bdbaaa376fe496e0cee2d2a155cdcc69fa19603c8f84d8e6eacfc4d7a585"


def main():
    if sys.argv[1:] == ["--a4-approach-plan"]:
        selected = ["--a4-shadow-plan"]
    elif sys.argv[1:] == ["--a4-approach-run",VERSION]:
        selected = ["--a4-shadow-run",VERSION]
    else:
        raise ValueError("Select the explicitly pinned OneCode program")
    required = ("assemble.py","free_hand.py.in","owner.py","trial.py","onecode.json",
                "putin_oven2.py","tools.json")
    pins = {n:host.trial.sha(HERE/n) for n in required}
    host.SLOT = "m8203"
    host.RUN = "r3-"+host.SLOT+"-"+str(host.SEED)
    host.AUTHORITY = dict(host.AUTHORITY, slot=host.SLOT, task_source=pins, program=VERSION,
              work="AgentHand V2 独立程序，验证仿真空手腕姿预演、执行与实测反馈。"
                   "右手提杯阶段原工具、原身体和手指控制、原判据。无模型、恢复或真机。")
    host.oven_trial = owner
    check_plan = host.preflight

    def verified(args):
        from .assemble import verify
        host.REQUIRE(verify() == VERSION, "wrong isolated candidate")
        binding, count = check_plan(args)
        host.REQUIRE(binding["program"] == VERSION and binding["launcher"] == pins["owner.py"]
                and binding["assembly_extension"] == pins["assemble.py"], "unverified owner")
        return binding, count

    host.preflight = verified
    sys.argv[1:] = selected
    return host.main()


if __name__ == "__main__":
    sys.exit(main())
