"""AgentHand V2 review entry. Commands do not activate a provider or enable robot output."""
import argparse
import json
import sys
import unittest

from .contract import capabilities
from .review.baseline import T, V, audit


def main(argv=None):
    p = argparse.ArgumentParser(prog="rsi_experiment.py hand v2", description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="offline capabilities and original signatures")
    group.add_argument("--test", action="store_true", help="deterministic fixtures only")
    group.add_argument("--results", action="store_true", help="recheck numerical receipts, no simulation")
    group.add_argument("--history", action="store_true", help="reconcile public historical receipts")
    group.add_argument("--a4-review", choices=["solver", "benchmark", "arms", "revisions", "v2-revisions", "door", "fresh", "reach", "routes", "depth", "posture", "withdraw", "wrist", "batch", "origins", "anchor"], help="A4 offline CPU review")
    opts = p.parse_args(argv)
    if opts.test:
        suite = unittest.defaultTestLoader.discover(str(V/"tests"), top_level_dir=str(T))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() and not result.skipped else 1
    if opts.check:
        from .review.delivery import verify
        result = dict(capabilities=capabilities(), baseline=audit(), documentation=verify(), entry="isolated_offline",
                      controlled_by="OneCode", model_calls=0, worker_launches=0, authority_changed=False)
    elif opts.results:
        from .review.results import readback
        result = readback()
    elif opts.history:
        from .review.history import audit_history
        result = audit_history()
    else:
        from .review.a4 import run
        result = run(opts.a4_review)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
