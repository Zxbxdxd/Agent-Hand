"""Public evidence projection alongside an unmodified OneCode program. No calls back into Toolkit."""
from time import perf_counter_ns

from rsi3_harness import classify_outcome, explain_preview
from .common import digest
from .contract import capabilities
from .registry import Binding, Registry
from .service import Service


class Observer:
    """Only reports what can be tied to a receipt. An unconfirmed command is not paired telemetry."""

    def __init__(self, session, program, tools, solver, scene, profiles):
        self.params = dict(session=session, program=program, tools=tools, solver=solver, scene=scene,
                           left_model=profiles["left"], right_model=profiles["right"],
                           left_calibration=digest("absent"), right_calibration=digest("absent"),
                           feedback=digest("kinematic-feedback/1"), world="simulation")
        self.state = 0
        self.known = {}
        self.solver_called = False
        self.past_preview = None
        self.source = capabilities()["revision"]

    def observe(self, seq, skill, args, raw, before, after, remaining_ms):
        start = perf_counter_ns()
        # Never copy observation.task, scores, simulator contacts or hidden stop conditions.
        out = {k: raw[k] for k in ("status", "completed", "reason", "declined", "physical_state_changed",
               "physics_advanced", "solver_status", "issue", "found", "execution_status",
               "stop_run", "physical_lock", "physical_state_unknown", "stopped_reason", "error",
               "protection_triggered", "control_status", "tracking", "obstruction", "clear_segments",
               "assessment", "observation_id", "frame_id", "hand_readbacks") if k in raw}
        prior = (before or {}).get("vision") or {}
        current = (after or {}).get("vision") or {}
        frame = prior.get("frame_id") or "unobserved"
        public = dict(vision=current, robot=(after or {}).get("robot", {}))
        outcome = classify_outcome(dict(skill=skill, args=args, output=out), public)
        row = dict(version=self.source, sequence=seq, tool=skill, state=self.state, frame_id=frame,
                   input_sha256=digest(args), output_sha256=digest(out), status=out.get("status"),
                   disposition=outcome["disposition"], execution_status=out.get("execution_status"),
                   grip="unknown", motion_authorized=False, returned_to_program=False)
        terms, missing, ids = [], [], []
        side, obj = args.get("side"), None
        if skill == "observe":
            self.known.clear()
            self.past_preview = None
            if not current.get("registered"):
                terms.append(dict(stage="observation", reason="not_visible"))
        if skill == "generate_grasps":
            self.solver_called |= out.get("solver_status") is not None
            obj = {k: args[k] for k in ("object_id", "observation_id", "object_region") if k in args}
            ids = [x["id"] for x in raw.get("candidates", [])]
            for c in raw.get("candidates", []):
                r = c.get("registration") or {}
                if (r.get("frame_id") == frame and r.get("observation_id") == args.get("observation_id")
                        and r.get("object_id") == args.get("object_id") and c["side"] == side):
                    self.known[c["id"]] = (self.state, frame, obj, side)
            row.update(candidates=len(ids), solver_status=out.get("solver_status"),
                       starts=raw.get("starts"), solve_ms=raw.get("solve_ms"))
            if not ids:
                terms.append(dict(stage="search", reason=out.get("solver_status") or "not_invoked",
                                  raw_code=out.get("issue") or out.get("reason"), source="B74"))
        if skill == "preview_bimanual":
            d = explain_preview(args, out, public)
            ids = d["candidate_ids"]
            row["preview_feasible"] = d["feasible"]
            row["issues"] = d["issues"]
            row["hypotheses_only"] = True
            for cid in ids:
                if cid not in self.known or self.known[cid][:2] != (self.state, frame):
                    terms.append(dict(stage="preview", reason="stale_binding", candidate_id=cid))
                else:
                    obj, side = self.known[cid][2:]
            for signal in d["evidence"]:
                if signal["level"] in ("rejection", "obstructed", "budget"):
                    segment = signal.get("segment")
                    terms.append(dict(stage="preview", reason=signal.get("reason") or signal["kind"],
                                 source=signal["source"], side=signal.get("side", side),
                                 segment_index=segment-1 if type(segment) is int and segment > 0 else None,
                                 segment_label=segment, adjustable=signal.get("adjust", []),
                                 missing=signal.get("missing", [])))
            for issue in d["issues"]:
                terms.append(dict(stage="preview", reason=str(issue), source="assessment.issues"))
            self.past_preview = (seq, self.state, frame, d["plan_sha256"], ids) if (
                d["feasible"] is True and d["current"] and d["plan_sha256"] and not terms) else None
        if skill == "move_bimanual":
            last, self.past_preview = self.past_preview, None
            if last and last[:4] == (seq-1, self.state, frame, digest(args)):
                ids = last[4]
                row["preview_sequence"] = last[0]
            else:
                missing.append("matched_preview")
            row["readbacks"] = len(out.get("hand_readbacks") or [])
            missing.extend(("paired_write_confirmation", "unloaded_calibration", "verified_object_following"))
        if outcome["disposition"] in ("locked", "reconcile") or out.get("execution_status") == "obstructed":
            terms.append(dict(stage="execution", reason=out.get("execution_status") or outcome["reason"],
                              raw_code=out.get("error") or outcome["reason"], source="public_receipt"))
        if out.get("status") == "declined":
            terms.append(dict(stage="entry", reason="declined", raw_code=out.get("reason")))
        b = Binding(**self.params, observation=args.get("observation_id") or frame, frame=frame, state=self.state)
        registry = Registry(b)
        registry.publish("request", "event", dict(candidate_refs=ids, object_ref=obj, side=side,
                         failures=terms, solver_called=self.solver_called, evaluated_state=b.key()))
        svc = Service(registry, enabled={"explain_grasp_failure"}, deadline_ns=start+int(remaining_ms*1e6))
        explanation = svc.call("explain_grasp_failure", dict(request_ref="event", candidate_refs=ids,
                                preview_ref=None, execution_ref=None), request_id="obs-"+str(seq),
                                remaining_ms=remaining_ms)
        row.update(first_failure=explanation.get("first_failure"), v2_status=explanation["status"],
                   missing=missing, solver_called=self.solver_called, candidate_ids=ids)
        if out.get("physical_state_changed") is True or outcome["disposition"] == "locked":
            self.state += 1
            self.known.clear()
            self.past_preview = None
        row["elapsed_ms"] = (perf_counter_ns()-start)/1e6
        return row
