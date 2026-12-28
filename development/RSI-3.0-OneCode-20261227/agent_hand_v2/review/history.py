"""Read public tool receipts only. No score file, task success or hidden state enters V2."""
from collections import Counter
import gzip
import json

import numpy as np
from rsi3_harness.diagnostics import Journal

from ..common import Decline, check, digest, fingerprint
from ..legacy import prove_preview
from .baseline import DATA, OVEN, T, relative

FILES = {
    "g0001": T/"runs/r3-g0001-13316/job/receipt/tools.json",
    "c0006": T/"runs/r3-c0006-13316/job/receipt/tools.json",
    "push-r08": DATA/"compact-push-20261224/jobs/push-r08-13314/receipt/tools.json",
    "oven2-25w": OVEN/"jobs/oven2-25w/receipt/tools.json",
    "lift-83": T/"runs/r3-m0083-17203/tools.json.gz",
    "lift-87": T/"runs/r3-m0087-17203/tools.json.gz",
}


def percentile(numbers):
    v = [float(x) for x in numbers if x is not None]
    return dict(n=len(v), p50=float(np.percentile(v, 50)) if v else None,
                p95=float(np.percentile(v, 95)) if v else None)


def receipts(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        rows = json.load(f)
    for r in rows:
        out = r["output"]
        # Old logs can include independent task state. Whitelist input channels for diagnostics.
        obs = out.get("observation") or {}
        robot = obs.get("robot") or {}
        out["observation"] = dict(vision=obs.get("vision") or {}, robot={
            k: robot[k] for k in ("base_T", "hands", "q_rad", "dq_rad_s", "time_s") if k in robot})
    return rows


def offered(args):
    return list(dict.fromkeys(h["candidate"] for row in args.get("segments", [])
                for s in ("left", "right") if (h := row.get(s) or {}).get("candidate")))


def trace(name, path):
    raw = receipts(path)
    safe = digest(raw)
    history = Journal(name, fingerprint(path), "offline")
    before = {}
    totals = Counter()
    timings = {}
    generations, previews, executions, errors, candidates = [], [], [], [], {}
    all_issues = Counter()
    for i, r in enumerate(raw, 1):
        skill, args, result = r["skill"], r["args"], r["output"]
        after = result["observation"]
        signature = digest({"skill": skill, "args": args, "output": result})
        d = history.record(skill, args, result, before, after)
        state, frame = d["state_version"], d["before_frame_id"]
        totals[skill] += 1
        timings.setdefault(skill, []).append(result.get("elapsed_s"))
        status = result.get("status")
        execution = result.get("execution_status")
        if status == "declined" or execution == "obstructed":
            errors.append(dict(sequence=i, tool=skill, status=status, execution_status=execution,
                               reason=result.get("reason") or (result.get("obstruction") or {}).get("reason"),
                               evidence=signature, disposition=d["disposition"]["disposition"]))
        if skill == "generate_grasps":
            ids = [c["id"] for c in result.get("candidates", [])]
            for cid in ids:
                candidates[cid] = dict(generation=i, state=state, frame=result.get("frame_id"),
                                       side=args["side"], object_id=args["object_id"])
            generations.append(dict(sequence=i, object_id=args["object_id"], side=args["side"],
                               candidates=len(ids), family=args["grasp_type"], found=result.get("found"),
                               solver=result.get("solver_status"), reason=result.get("issue"),
                               solve_ms=result.get("solve_ms"), status=status, evidence=signature))
        elif skill == "preview_bimanual":
            p = d["preview"]
            ids = offered(args)
            matched = {cid: candidates[cid] for cid in ids if cid in candidates and
                       candidates[cid]["state"] == state and candidates[cid]["frame"] == frame}
            terms = list(p.get("issues", []))
            all_issues.update(str(v) for v in terms)
            item = dict(sequence=i, frame=frame, state=state, mode=p["mode"], feasible=p["feasible"],
                        current=p["current"], linked=matched, issues=terms,
                        causes=[dict(reason=e["reason"], source=e["source"], side=e.get("side"),
                                     segment=e.get("segment")) for e in p["evidence"][:6]],
                        status=status, evidence=signature, plan_sha256=p["plan_sha256"])
            try:
                proof = prove_preview(args, result, before)
            except Decline as error:
                proof = dict(status=error.status, reason=error.reason, motion_authorized=False)
            item["original_path_evidence"] = proof
            previews.append(item)
        elif skill == "move_bimanual":
            hands = after["robot"].get("hands", {})
            pending = ["verified_write", "calibrated_residuals", "comparable_object_following"]
            if not result.get("hand_readbacks"):
                pending.append("hand_readbacks")
            link = d.get("matched_preview")
            linked = next((pr["linked"] for pr in previews if pr["sequence"] == link), {})
            executions.append(dict(sequence=i, preview=link, status=status, execution_status=execution,
                                   frame=frame, state=state, linked=linked,
                                   args_sha256=digest(args), evidence=signature,
                                   available={s: sorted(set(hands.get(s, {})) &
                                              {"command_rad","encoder_rad","wrist_fk","fk"})
                                              for s in ("left","right")},
                                   disposition=d["disposition"]["disposition"], missing=pending,
                                   grip="unknown", measured_force_N=None))
        before = after
    check(digest(raw) == safe, "receipt_mutation")
    failures = Counter(e["execution_status"] or e["status"] for e in errors)
    return dict(path=relative(path), file_sha256=fingerprint(path), public_projection_sha256=safe,
                calls=len(raw), by_skill=dict(totals), status_counts=dict(failures),
                recorded_solver_ms=percentile(r["solve_ms"] for r in generations),
                recorded_call_s={s: percentile(v) for s, v in timings.items()},
                recorded_call_totals_s={s: sum(x for x in v if x is not None)
                                        if all(x is not None for x in v) else None for s, v in timings.items()},
                candidates=sum(r["candidates"] for r in generations), generation=generations,
                preview=previews, preview_issues=dict(all_issues), preview_pass=sum(
                    r["feasible"] is True for r in previews), execution=executions, exceptions=errors,
                linked_previews=sum(bool(r["linked"]) for r in previews),
                linked_moves=sum(bool(r["linked"]) for r in executions),
                new_captures=0, dispatches=0, robot_output=False, physics_advanced=False)


def audit_history():
    cases = {name: trace(name, path) for name, path in FILES.items()}
    check(cases["push-r08"]["calls"] == 22 and cases["oven2-25w"]["calls"] == 166 and
          cases["oven2-25w"]["status_counts"] == {"declined": 6, "obstructed": 8}, "legacy_regression")
    from .cap_history import review
    return dict(scope="historical_public_receipts_only", recordings=cases, old_cap_signals=review(),
                calls=sum(v["calls"] for v in cases.values()), algorithm_outputs_replayed=False,
                independent_acceptance=None, timed_accepted=None)
