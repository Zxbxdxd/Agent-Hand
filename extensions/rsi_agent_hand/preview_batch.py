"""Exact, per-invocation reuse for the Agent's ordered placement alternatives."""
from copy import deepcopy

from .common import require, rigid


class PlacementBatch:
    def __init__(self, arguments):
        self.mode = arguments.get("placement_scope", "all")
        require(self.mode in ("all", "first_ready"), "invalid_placement_scope")
        self.requested = "placement_scope" in arguments
        # Validate even the unassessed suffix. Do not issue any partial offers
        # for a malformed request. No state survives this skill invocation.
        self.poses = [(x, rigid(x)) for x in arguments["world_T_objects"]]
        self.results = {}
        self.reused = []

    def evaluate(self, index, fn):
        # No spatial tolerance. All non-pose parameters, hand state and
        # registrations are identical within this read-only invocation.
        if not self.requested:
            return fn()
        key = self.poses[index][1].tobytes()
        if key not in self.results:
            self.results[key] = fn()
        else:
            self.reused.append(index)
        return deepcopy(self.results[key])

    def stop(self, row):
        return self.mode == "first_ready" and bool(row.get("place_arguments"))

    def receipt(self, result):
        if self.requested:
            n = len(result["assessments"])
            result["preview_coverage"] = {
                "mode": self.mode, "requested": len(self.poses), "assessed": n,
                "transfer_solves": len(self.results), "reused_indices": self.reused,
                "deferred_indices": list(range(n, len(self.poses))),
                "complete_set": n == len(self.poses),
                "deferred_status": "not_assessed_by_this_call",
            }
        return result

