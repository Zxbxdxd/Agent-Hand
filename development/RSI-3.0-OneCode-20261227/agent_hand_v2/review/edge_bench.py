"""Separate near-terminal challenge. Freeze policy and previously fitted baseline before new measurements."""
import base64
import gzip
import json
from time import time

from .baseline import DATA, SOLVER, read
from .bench_protocol import PIN as PREVIOUS, DESIGN as BASE
from .history import percentile
from .solver import install_paths
from ..calibration import geometry_profile
from ..common import Budget, canonical, check, digest, fingerprint
from ..obstruction import predict_still

NAME = "hand-v2-terminal-window-20261227"
PARENT = DATA/"agenthand-v2-20261227/hand-v2-encoders-20261227/result.json"
CASES = [[.36, .90], [.52, 1.02], [.60, 1.10]]


def plan():
    previous = read(PARENT)["result"]
    check(previous["protocol"] == PREVIOUS and previous["design"] == BASE, "previous_phase")
    design = dict(BASE, schema="revo2-terminal-window/1", study="unseen_weak_obstructions",
           load_free_training_fractions=[], test_fractions=[t for t, _ in CASES],
           stop_coordinate="measured CAD marker evaluated at target fraction times the listed factor",
           target_and_marker_fractions=CASES, empty_trials=6, passive_stop_trials=30, validation_units_n=180,
           calibration=digest(previous["profiles"]), parent=PREVIOUS, baseline_refit=False,
           acceptance="descriptive_only_keep_original_thresholds", retain="sensor windows and independent labels")
    return design, digest(design)


def _pack(record):
    return base64.b64encode(gzip.compress(canonical(record).encode(), compresslevel=5, mtime=0)).decode()


def run(root, allow, oven):
    from .bench_world import collect, score
    from pathlib import Path
    ticket = read(root/"metrology-admission.json")
    authority = ticket["authority"]
    design = ticket["protocol_document"]
    check(authority["task"] == "revo2_obstruction" and authority["enabled"] and
          authority["simulation_only"] and not authority["robot_output"] and not authority["model_api"]
          and authority["server"] == "A4" and authority["scope"] == NAME and authority["attempts"] == 1
          and authority["protocol"] == ticket["protocol"] == digest(design) and
          design["target_and_marker_fractions"] == CASES and design["parent"] == PREVIOUS and
          design["calibration"] == digest(ticket["profiles"]), "invalid_scope")
    factory = install_paths(allow, oven)
    provider = factory(allow/"hands", root/"hand")
    from rsi_revo2 import control
    import mujoco
    controller = Path(control.__file__)
    pin = read(allow/"inventory.json")["runtime/rsi_revo2/control.py"]
    check(controller == allow/"runtime/rsi_revo2/control.py" and fingerprint(controller) == pin
          and mujoco.__version__ == "3.3.6", "controller_identity")
    rows, labels, raw, steps = [], [], [], 0
    for side in design["sides"]:
        hand = provider.hands[side]
        profile = geometry_profile(hand.spec)
        path = allow/"hands"/side/"collision.xml"
        for fraction, ratio in CASES:
            for stop in design["test_fixtures"]:
                check(time() < authority["source_authority"]["expires_utc"] and not (root/"stop").exists(),
                      "stopped")
                name = "window-"+str(len(rows))
                data, label, count = collect(path, hand.spec, hand, side, fraction, stop, name, ratio=ratio)
                prediction = predict_still(data, profile, ticket["profiles"][side], Budget(250))
                rows.append(dict(series=name, side=side, input_sha256=digest(data), prediction=prediction,
                                 fraction=fraction, ratio=ratio))
                # Separate storage paths. No ground truth, physical force or fixture identity in data.
                raw.append(data)
                labels.append(label)
                steps += count
    frozen = digest(rows)
    scores = score(rows, labels)
    check(digest(rows) == frozen and 5*len(rows) == design["validation_units_n"], "wrong_count")
    return dict(scope="isolated_dynamic_metrology_not_whole_body", design=design, protocol=digest(design),
                version=mujoco.__version__, original_controller=pin, solver=SOLVER, physics_steps=steps,
                calibrated_for_field=False, force_input=False, camera_frames=0, model_api=False,
                robot_output=False, body_controller="not_present", profiles=ticket["profiles"],
                predictions=rows, frozen_predictions=frozen, windows_gzip_b64=_pack(raw),
                evaluation_gzip_b64=_pack(labels), independent_contact_scoring=scores,
                window_processing_ms=percentile(r["prediction"]["elapsed_ms"] for r in rows),
                independent_task_acceptance=None, timed_accepted=None)


def replay(entry):
    """Offline parity check. Decode the separate labels only after all current predictions are sealed."""
    from .baseline import ALLOW
    from .bench_world import score

    def decode(key):
        return json.loads(gzip.decompress(base64.b64decode(entry[key], validate=True)))
    design, sha = plan()
    check(entry["protocol"] == sha and entry["design"] == design and
          digest(entry["profiles"]) == design["calibration"], "predeclared_model")
    raw = decode("windows_gzip_b64")
    outputs = []
    for window, recorded in zip(raw, entry["predictions"], strict=True):
        side = window["side"]
        profile = geometry_profile(read(ALLOW/"hands"/side/"profile.json"))
        check(digest(window) == recorded["input_sha256"], "window_digest")
        fresh = predict_still(window, profile, entry["profiles"][side], Budget(250))
        check(all(fresh[k] == recorded["prediction"][k] for k in
              ("blocked", "residual_rad", "missing", "measured_force_N", "grip",
               "release_verified", "last_submission", "motion_authorized")), "diagnostic_mismatch")
        outputs.append(dict(series=window["series"], prediction=fresh))
    check(score(outputs, decode("evaluation_gzip_b64")) == entry["independent_contact_scoring"],
          "label_or_metric_drift")
    return len(outputs)
