"""Child of the unified review command. Never opens an RPC port or starts a worker."""
import json
from pathlib import Path
import sys

from rsi_code import disk_budget
from ..common import check


def main(mode):
    base = Path("/shared/zxb-1/runtime/rsi-code/checks")
    root = Path.cwd()
    check(root.parent == base and root.name.startswith(".agenthand-v2-review-") and
          root.resolve() == root, "expected_private_scratch")
    disk_budget._LOCK_ROOT = base
    allow = base/"onecode-mc23-chair24a"
    oven = base/"onecode-mc23-oven2"
    with disk_budget.reserve(root) as admission:
        if mode == "solver":
            from .solver import compare_inputs
            result = compare_inputs(root, allow, oven)
        elif mode == "benchmark":
            from .benchmark import run
            result = run(allow/"hands")
        elif mode in ("revisions","v2-revisions"):
            from .revisions import run
            result = run(root, allow, oven, variant=mode=="v2-revisions")
        elif mode == "metrology":
            with (root/"metrology-admission.json").open() as f:
                ticket = json.load(f)
            if "protocol_document" in ticket:
                from .edge_bench import run
            else:
                from .bench import run
            result = run(root, allow, oven)
        elif mode == "door":
            from .door import run
            result = run(root, allow, oven)
        elif mode in ("fresh","reach","routes","depth","posture","withdraw","wrist"):
            from .fresh import run
            result = run(root, allow, oven, variant=mode!="fresh", expanded=mode=="routes",depth=mode in ("depth","posture","withdraw","wrist"),empty=mode in ("posture","withdraw","wrist"),retreat=mode in ("withdraw","wrist"),turn=mode=="wrist")
        elif mode in ("origins","anchor"):
            from .disagreement import run
            result = run(root, allow, oven, anchored=mode=="anchor")
        elif mode == "batch":
            from .batch import run
            result = run(root, allow, oven)
        elif mode == "arms":
            from .arm_review import run
            result = run(root, allow, oven)
        else:
            raise ValueError("unknown review")
        result.update(admission=admission, server="A4", gpu=False)
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1])
