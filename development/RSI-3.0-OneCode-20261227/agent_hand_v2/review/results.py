"""Read back recorded evidence and verify denominators without running another trial."""
from __future__ import annotations
from collections import Counter
import zipfile
import hashlib
import json

from .baseline import DATA, SOLVER, read
from .history import FILES, percentile
from .bench_protocol import DESIGN, PIN
from ..common import digest, check, fingerprint

D = DATA/"agenthand-v2-20261227"


def remote(name):
    receipt = read(D/(name+".json"))
    check(receipt["scratch_removed"] and receipt["result"]["server"] == "A4" and
          receipt["result"]["admission"]["allowed"], "incomplete_remote_receipt")
    return receipt["result"]


def verify_metrology(folder, *, edge=False):
    from . import edge_bench
    design, protocol = edge_bench.plan() if edge else (DESIGN, PIN)
    ticket = read(folder/"scope-closed.json")
    check(ticket["experiments_paused"] and len(ticket["scoped_authorizations"]) == 1, "scope")
    grant = ticket["scoped_authorizations"][0]
    check(grant["enabled"] is False and grant["protocol"] == protocol and grant["attempts"] == 1 and
          grant["robot_output"] is grant["model_api"] is grant["automatic_dispatch"] is False, "grant")
    with zipfile.ZipFile(folder/"frozen-source.zip") as z:
        for name, sha in grant["files"].items():
            check(hashlib.sha256(z.read("agent_hand_v2/"+name)).hexdigest() == sha, "snapshot_changed")
    loaded = read(folder/"result.json")
    entry = loaded["result"]
    check(loaded["scratch_removed"] and entry["server"] == "A4" and entry["admission"]["allowed"]
          and entry["design"] == design and digest(design) == entry["protocol"] == protocol, "protocol")
    check(entry["frozen_predictions"] == digest(entry["predictions"]) and entry["force_input"] is False and
          entry["robot_output"] is False and entry["camera_frames"] == 0, "unexpected_evidence_channel")
    score = entry["independent_contact_scoring"]
    counts, sides = Counter(), {}
    for x, y in zip(entry["predictions"], score["labels"], strict=True):
        p = x["prediction"]
        check(x["series"] == y["series"] and p["motion_authorized"] is False and p["grip"] == "unknown"
              and p["measured_force_N"] is None and p["release_verified"] is None, "overclaim")
        check(y["labels"].keys() == p["blocked"].keys(), "label_set")
        for digit, label in y["labels"].items():
            est = p["blocked"][digit]
            code = "intermittent" if label is None else "unknown" if est is None else (
                    "tp" if est and label else "tn" if not est and not label else "fp" if est else "fn")
            counts[code] += 1
            sides.setdefault(x["side"], Counter())[code] += 1
    check(sum(counts.values()) == design["validation_units_n"] and counts == Counter(score["counts"]),
          "metrology_count_mismatch")
    return dict(scope=entry["scope"], trials=len(entry["predictions"]), unit="one_validation_finger_per_trial",
                train_unloaded=len(design["load_free_training_fractions"])*len(design["sides"]),
                counts=score["counts"], sides=sides, window_ms=DESIGN["final_window_ms"],
                elapsed_ms=entry["window_processing_ms"], physics_steps=entry["physics_steps"],
                original_controller=entry["original_controller"], scope_closed=True,
                raw_windows_retained=edge, grip_accuracy=None, release_accuracy=None,
                failed_examples=score["failures"], model_sha256=digest(entry["profiles"]),
                replayed=edge_bench.replay(entry) if edge else None,
                false_positive_rate=score["false_positive_rate"], false_negative_rate=score["false_negative_rate"])


def reviewed_arms(solver, arms):
    lookup = {c["id"]: c for r in solver["comparisons"] for c in r["candidates"]}
    check(len(lookup) == solver["total_candidates"] and solver["solver_sha256"] == SOLVER, "solver")
    cases = {}
    for name in ("cup_view", "paired_view", "grip_view"):
        probes = [x for x in arms["tests"] if x["input"] == name]
        check(probes and all(k in lookup for x in probes for k in x["candidate_ids"]), "cross-run identity")
        for x in probes:
            p = x["body_preview"]
            check(p["commands_dispatched"] == 0 and not p["workspace_verified"]
                  and not p["motion_authorized"] and not x["motion_authorized"], "precheck")
        v = [q["body_preview"] for q in probes]
        feasible = [q for q in v if q["feasible"]]
        cases[name] = dict(attempted=len(v), robot_pass=len(feasible),
                    issues=dict(Counter(k for q in v for k in q["issues"])),
                    wrist_mm_all=percentile(q["wrist_mm"] for q in v),
                    wrist_deg_all=percentile(q["wrist_deg"] for q in v),
                    wrist_mm_pass=percentile(q["wrist_mm"] for q in feasible),
                    wrist_deg_pass=percentile(q["wrist_deg"] for q in feasible),
                    compute_ms=percentile(q["elapsed_ms"] for q in probes))
    return dict(scope=arms["scope"], cases=cases, robot_screens=arms["robot_screens"],
                active_candidate_ids=len({k for x in arms["tests"] for k in x["candidate_ids"]}),
                full_previews=arms["full_environment_previews"], physical_acceptance=None)


def readback():
    history = read(D/"history.json")
    for key, rec in history["recordings"].items():
        check(rec["file_sha256"] == fingerprint(FILES[key]), "recording_changed")
    solver, arms, edit = (remote(k) for k in ("solver", "arms", "revisions"))
    check(all(x["original_verified"] and (x["b74_recheck"] is None or
              not x["b74_recheck"]["motion_authorized"]) for x in edit["cases"]), "unexpected_action")
    check({x["parent_id"] for x in edit["cases"]} == {c["id"] for r in solver["comparisons"]
          if r["input"]=="grip_view" for c in r["candidates"]}, "revision_identity")
    metrics = verify_metrology(D/"hand-v2-encoders-20261227")
    edge = verify_metrology(D/"hand-v2-terminal-window-20261227", edge=True)
    check(metrics["model_sha256"] == edge["model_sha256"], "different calibration")
    door = remote("door")
    check(door["no_multiframe_fusion"] and not door["physics_steps"], "unexpected_advance")
    v2edit=remote("v2-revisions")
    check(all(x["original_verified"] and not (x["b74_recheck"] or {}).get("motion_authorized")
              for x in v2edit["cases"]), "revision_check")
    cost = remote("benchmark")
    return dict(scope="development_evidence_separated", pressure_input=False,
                historical_calls=history["calls"], recordings=len(history["recordings"]),
                compute_only={k:v["warm_wall_ms"] for k,v in cost["cases"].items()},
                simulated_digit_obstruction=metrics, terminal_challenge=edge,
                door_views=[dict(public_sequence=c["sequence"], registered_single_frame=True,
                candidate_count=len(c["candidates"]), first_out_of_range=sum(
                    x["continuous"]["first_unreachable_rad"] == 0 for x in c["candidates"]),
                minimum_optimistic_horizontal_shift_m=min(
                    (x["horizontal"]["lower_bound_m"] for x in c["candidates"] if
                     x["horizontal"]["status"] == "bound_only"), default=None)) for c in door["cases"]],
                geometry=dict(candidates=solver["total_candidates"],
                calls=solver["calls"], cold_ms=solver["setup_ms"], b74_wall_ms=solver["b74_ms"],
                b74_internal_ms=percentile(x["solver_ms"] for x in solver["comparisons"]),
                timeout=sum(x["timeout"] is True for x in solver["comparisons"]),
                reasons=Counter(x["reason"] for x in solver["comparisons"] if x["reason"])),
                arm_precheck=reviewed_arms(solver, arms), synthetic_revisions=dict(cases=edit["evaluated"],
                  proposals=edit["proposed"], local_checked=edit["checked"], dispatched=0),
                b74_replaced=False, robot_output=False, real_calibration=None, verified_grip_accuracy=None,
                task_improvement=None, shadow=shadow_result(),
                v2_revisions={k:v2edit[k] for k in ("evaluated","proposed","checked","scope","execution")},
                post_run=same_observation(), active_candidate=assessment_delta())


def shadow_result():
    folder = D/"simulation/r3-m8202-17203"
    if not folder.exists():
        return dict(activated=False, physical_result=None)
    from lab.oven_audit import archived
    base = archived(folder)
    events = [json.loads(x) for x in (folder/"agent-hand-v2.jsonl").read_text().splitlines()]
    check(all(e["sequence"] == i+1 and not e["motion_authorized"] and not e["returned_to_program"]
              for i,e in enumerate(events)), "observer_side_effect")
    return dict(activated=True, runtime_scope="read_only_shadow", run=folder.name, calls=len(events),
                tool_counts=Counter(x["tool"] for x in events),
                v2_ms=percentile(x["elapsed_ms"] for x in events),
                diagnostic_status=Counter(x["v2_status"] for x in events),
                candidate_link_count=sum(bool(x["candidate_ids"]) for x in events if x["tool"]=="preview_bimanual"),
                original_program=base["candidate"], original_acceptance=base["accepted"],
                original_timed_accepted=base["timed_accepted"], gpu_idle_on_close=base["gpu_idle_on_close"],
                v2_selected_actions=0, physical_result_attributable_to_v2=None)


def assessment_delta():
    """Refusals stay refusals even when a standalone re-solve was nominally feasible."""
    from .disagreement import FOLDER
    from .history import receipts
    from ..candidate.assemble import verify

    result = observed_candidate(FOLDER)
    check(verify()==result["program"], "candidate_version")
    packet = read(FOLDER/"offline-audit.json")
    parent = D/"simulation/r3-m8202-17203"
    for folder, cleanup in ((parent,"remote-cleanup"),(FOLDER,"cleanup-m8203")):
        native = read(folder/"offline-audit.json")["native"]
        check(native["body_references_equal"] and native["submitted_history_equal"]
              and native["gains"]=="native_fp32" and native["unmatched_first_substep_axes"]==0, "native_guard")
        proof = read(D/(cleanup+".json"))
        archive = read(folder/"vault.json")["archive"]
        check(proof["worker_exit_code"]==0 and proof["reconciled"] and proof["scope_closed"]
              and proof["verified_files"]==archive["count"] and
              proof["verified_archive_sha256"]==archive["sha256"], "remote_ledger")
    baseline = read(parent/"release.json")
    current = read(FOLDER/"release.json")
    check(all(current[k]==baseline[k] for k in ("models","demo","graph","control","runtime","seeds")),
          "changed_control_or_task")
    rows = receipts(FOLDER/"tools.json.gz")
    pre, move = rows[13:15]
    checked = pre["output"]["assessment"]
    check(pre["skill"]=="preview_bimanual" and move["skill"]=="move_bimanual" and
          pre["args"]["segments"]==move["args"]["segments"] and checked["feasible"] is True
          and move["output"]["status"]=="declined" and move["output"]["physical_state_changed"] is False,
          "different_original_decision")
    a,b = (remote(key) for key in ("origins","anchor"))
    check(a["exposure"]==b["exposure"] and a.get("anchored") in (None,False) and b["anchored"] is True, "replay_inputs")
    matching = []
    for data in (a,b):
        item = data["paired_results"][0]
        check(item["fixed_request_sha"]==digest(pre["args"]["segments"]) and item["name"]=="issued",
              "nonidentical_request")
        matching.append([r["feasible"] for r in item["previews"]])
    from ..legacy import reconcile_execution
    conclusion = reconcile_execution(pre["args"],pre["output"],move["args"],move["output"])
    check(conclusion["executed"] is False and conclusion["reason"] == "preexecution_refused",
          "refusal_attribution")
    return dict(simulation=result, preview_sequence=14, execution_sequence=15, comparison=conclusion,
                preview_accepted=checked["feasible"], execution_status=move["output"]["status"],
                execution_reason=move["output"]["reason"], state_changed=move["output"]["physical_state_changed"],
                physical_clock_advanced=move["output"]["physics_advanced"], refusal=packet["runner_motion_decline"],
                elapsed_between_origins_s=b["time_s"], peak_joint_change_rad=b["peak_measured_joint_change_rad"],
                palm_drift=b["palm_drift"], left_goal_difference=b["left_goal_difference"],
                measured_recheck_feasible=matching[0], anchored_recheck_feasible=matching[1],
                cause_identified=False, conflicting_link=None, authoritative="original_execution_refusal",
                control_and_task_shared=True, action_retry=False)

def observed_candidate(folder):
    """Validate the host's audit and correlate the public tool ledger by order and request digest."""
    from lab.oven_audit import archived
    from .history import receipts
    result = archived(folder)
    rows = receipts(folder/"tools.json.gz")
    events = [json.loads(x) for x in (folder/"agent-hand-v2.jsonl").read_text().splitlines()]
    check(len(rows)==len(events) and all(e["sequence"]==i+1 and not e["motion_authorized"]
              and not e["returned_to_program"] and e["tool"]==rows[i]["skill"] and
              e["input_sha256"]==digest(rows[i]["args"]) for i,e in enumerate(events)), "missing_observation")
    summary = read(folder/"approach-check.json")
    candidates = [c for x in rows if x["skill"]=="generate_grasps" for c in x["output"].get("candidates", [])]
    plans = [r["output"].get("assessment") or {} for r in rows if r["skill"]=="preview_bimanual"]
    return dict(run=folder.name, program=result["candidate"], calls=len(rows), solver_requests=sum(
                x["skill"]=="generate_grasps" for x in rows), returned=len(candidates),
                local_pass=sum(c.get("feasible") is True for c in candidates),
                minimum_reach_fraction=min((c["arm_fit"]["wrist_reach_fraction"] for c in candidates),default=None),
                flags=Counter(y for c in candidates for y in c["arm_fit"]["flags"]),
                previews=len(plans), approved=sum(p.get("feasible") is True for p in plans),
                preview_issues=Counter(t for p in plans for t in p.get("issues",[])),
                original_feedback_version=read(folder/"binding.json")["feedback_policy"]["version"],
                candidate_motion_sent=any(r.get("contact_plan_sent") is True for r in summary["shots"]),
                outcome=result["outcome"], task_accepted=result["accepted"],
                timed_accepted=result["timed_accepted"], original_lift=result["independent_metrics"]["method_evidence"]["lifted"],
                elapsed_s=result["elapsed_s"], simulated_s=result["simulation_s"],
                archive_verified=read(folder/"vault.json")["archive"]["verified"],
                gpu_idle_on_close=result["gpu_idle_on_close"], v2_status=Counter(e["v2_status"] for e in events))


def same_observation():
    from .fresh import FOLDER, reconcile
    from .history import receipts
    live = observed_candidate(FOLDER)
    rows = receipts(FOLDER/"tools.json.gz")
    fresh, fit, routes, depth, batch = map(remote, ("fresh","reach","routes","depth","batch"))
    check(fit["receipt"] == fresh["receipt"] == routes["receipt"] == depth["input_source"] == batch["evidence"] ==
          fingerprint(FOLDER/"tools.json.gz"), "different_public_input")
    check(fresh["frame_id"] == fit["frame_id"] == routes["frame_id"] == depth["exposure"]["frame_id"],
          "unmatched_exposure")
    requests = [x["request"] for x in fresh["limited_replan"]]
    check(requests == [x["request"] for x in fit["limited_replan"]] ==
          [x["request"] for x in routes["limited_replan"]] and
          digest(requests) == batch["inputs_sha256"], "request_changed")
    for x in depth["original"]:
        observed = rows[x["sequence"]-1]
        assessment = observed["output"]["assessment"]
        env = assessment["environment"]
        check(digest(observed["args"]["segments"]) == x["trajectory_digest"] and
              x["issues"] == assessment["issues"] and x["feasible"] == assessment["feasible"] and
              x["hits"] == env["hits"][:6] and x["depth_points"] == env["depth_points"], "preflight_drift")
    a,b = (batch["reports"][k] for k in ("separate", "batch"))
    check(batch["same_ids_paths_rejections"] and all(a[k] == b[k] for k in (
        "candidates","path_digest","starts","attempted","rejection_digest","search_complete")),
          "batch_mismatch")
    alternatives = {}
    for kind in ("posture","withdraw","wrist"):
        data = remote(kind)
        check(data["input_source"] == batch["evidence"] and
              data.get("contact_permitted",data.get("contact_approval")) is False, "unauthorized_reference")
        cases = data["hypotheses"]
        alternatives[kind] = dict(tested=len(cases), feasible=sum(x["feasible"] is True for x in cases),
                                   contact_permission=False)
    def rate(rows):
        return dict(checked=len(rows), passed=sum(x["body_preview"]["feasible"] for x in rows))
    return dict(source=live, new_views=0, prior_previews_matched=len(depth["original"]),
        baseline=reconcile(fresh), reach_objective=reconcile(fit), unique_trajectories=routes["unique_paths"],
        robot_only=rate(routes["nominal_paths"]), robot_only_with_partner=rate(routes["free_arm_hypotheses"]),
        depth_checked=len(depth["candidate_paths"]), depth_and_visibility_pass=sum(
            p["feasible"] for p in depth["candidate_paths"]), noncontact=alternatives,
        solve_pair=dict(regular_ms=a["elapsed_ms"], reused_ms=b["elapsed_ms"], reused=b["reused"],
                        attempts=b["starts"], wall_ratio=batch["wall_ratio"],
                        reduction=1.-b["elapsed_ms"]/a["elapsed_ms"], equivalent=True))
