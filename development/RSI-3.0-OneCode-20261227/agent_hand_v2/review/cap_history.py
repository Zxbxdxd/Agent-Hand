"""Explain old cap signals with provenance. Never inherit its thresholds, controller or success labels."""
from collections import Counter

from ..common import check, digest, fingerprint
from ..registry import Binding, Registry
from ..service import Service
from .baseline import ROOT, read, relative


def review():
    records = {}
    for scenario in ("nominal","challenge"):
        p = ROOT/"exports/AgentHand-P3-v1"/scenario/"feedback.json"
        rows = read(p)
        transmissions, events = [], []
        for i, row in enumerate(rows):
            if row.get("state") == "transmission":
                transmissions.append(dict(view=row["view"], time_s=row["time_s"],
                    wrist_deg=row["wrist_deg"], cap_deg=row["cap_deg"],
                    wrist_minus_cap_deg=row["wrist_deg"]-row["cap_deg"]))
            elif row.get("state") == "request":
                # An observation of a request for recovery, not a new classification from hidden parameters.
                issue = row["issue"]
                raw = row["evidence"]
                missing = ["paired_send_sequence", "device_calibration", "registered_support", "measured_wrist_limit"]
                diagnostic = dict(stage="execution", source="legacy_feedback", side="right", reason=issue,
                                  raw_code=issue, tool_sequence=i+1, missing=missing)
                details = {}
                if "blocked_rad" in raw:
                    digit = min(raw["blocked_rad"], key=raw["blocked_rad"].get)
                    details.update(least_blocked_digit=digit,
                                   blocked_rad=raw["blocked_rad"][digit],
                                   open_error_rad=raw["open_error_rad"][digit])
                if "wrist_deg" in raw and "cap_deg" in raw:
                    details["wrist_minus_cap_deg"] = raw["wrist_deg"]-raw["cap_deg"]
                # The adapter knows the receipt only, not a live candidate or a certified hand profile.
                absent = digest(None)
                binding = Binding("cap-history", absent, absent, absent, absent, absent, absent,
                                  absent, absent, fingerprint(p), row["view"], row["view"], i, "archive")
                s = Registry(binding)
                s.publish("request", "legacy", dict(candidate_refs=[], failures=[diagnostic],
                         side="right", solver_called=None, object_ref=None))
                r = Service(s, enabled={"explain_grasp_failure"}).call("explain_grasp_failure",
                       dict(request_ref="legacy", candidate_refs=[], preview_ref=None, execution_ref=None),
                       request_id="historic-"+str(i), remaining_ms=100)
                check(r["status"] == "completed" and not r["motion_authorized"], "cap_diagnostic")
                events.append(dict(view=row["view"], time_s=row["time_s"], recorded_issue=issue,
                                   measured=details, diagnosis=r["first_failure"], regrasp_authorized=False))
        records[scenario] = dict(samples=len(rows), file=relative(p), sha256=fingerprint(p),
                                 states=dict(Counter(x["state"] for x in rows)), transmission=transmissions,
                                 historic_events=events)
    return dict(scope="historical_three_digit_signals_not_new_scoring", records=records,
                new_recovery_requests=0, physics_steps=0, real_calibration=None, task_success=None)
