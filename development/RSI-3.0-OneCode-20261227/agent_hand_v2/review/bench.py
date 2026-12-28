"""A4, hand-only, frozen metrology protocol. Never supplies a robot or Agent connection."""
from __future__ import annotations

from time import time

from .baseline import SOLVER, read
from .bench_protocol import DESIGN, PIN
from .solver import install_paths
from .history import percentile
from .. import DIGITS
from ..calibration import geometry_profile
from ..common import Budget, check, digest, fingerprint
from ..obstruction import fit_still_unloaded, predict_still

STOP = 1798409383


def run(root, allow, oven):
    from .bench_world import collect, score
    ticket = read(root/"metrology-admission.json")
    check(ticket["protocol"] == PIN and ticket["authority"]["enabled"] is True and
          ticket["authority"]["task"] == "revo2_obstruction" and ticket["authority"]["simulation_only"]
          and not ticket["authority"]["robot_output"] and ticket["authority"]["model_api"] is False
          and ticket["authority"]["server"] == "A4" and ticket["authority"]["attempts"] == 1,
          "scope")
    factory = install_paths(allow, oven)
    provider = factory(allow/"hands", root/"hand")
    from rsi_revo2 import control
    from pathlib import Path
    import mujoco
    controller = Path(control.__file__)
    pin = read(allow/"inventory.json")["runtime/rsi_revo2/control.py"]
    check(controller == allow/"runtime/rsi_revo2/control.py" and fingerprint(controller) == pin,
          "controller_identity")
    check(mujoco.__version__ == "3.3.6", "runtime")
    cfg = dict(pair_delay_ns=round(DESIGN["step_s"]*1e9), min_contact_ns=DESIGN["continuous_ms"]*10**6,
               limit_margin_rad=DESIGN["limit_margin_rad"], off_ratio=DESIGN["off_ratio"],
               minimum_threshold_rad=DESIGN["minimum_threshold_rad"])
    steps = 0
    rows, labels, calibrations = [], [], {}
    for side in DESIGN["sides"]:
        hand = provider.hands[side]
        p = geometry_profile(hand.spec)
        path = allow/"hands"/side/"collision.xml"
        samples = []
        for count, fraction in enumerate(DESIGN["load_free_training_fractions"]):
            check(time() < STOP and not (root/"stop").exists(), "stopped")
            data, _, k = collect(path, hand.spec, hand, side, fraction, None, side+"-train-"+str(count))
            samples.append(data)
            steps += k
        model = fit_still_unloaded(p, samples, cfg)
        calibrations[side] = model
        for fraction in DESIGN["test_fractions"]:
            for stop in DESIGN["test_fixtures"]:
                check(time() < STOP and not (root/"stop").exists(), "stopped")
                series = "sample-"+str(len(rows))
                data, truth, k = collect(path, hand.spec, hand, side, fraction, stop, series)
                steps += k
                # Only hand encoder vectors, actual submissions and timestamps cross this boundary.
                prediction = predict_still(data, p, model, Budget(250))
                rows.append(dict(side=side, series=series, input_sha256=digest(data),
                                 last_measured_rad=data["samples"][-1]["measured_rad"],
                                 sent_rad=data["commands"][data["samples"][-1]["command_ref"]]["sent_rad"],
                                 prediction=prediction))
                labels.append(truth)
    frozen = digest(rows)
    verdict = score(rows, labels)
    check(frozen == digest(rows) and len(rows)*len(DIGITS) == DESIGN["validation_units_n"],
          "prediction_changed")
    return dict(scope="isolated_dynamic_metrology_not_whole_body", design=DESIGN, protocol=PIN,
                version=mujoco.__version__, original_controller=pin, solver=SOLVER, physics_steps=steps,
                raw_temperature="not_measured", calibrated_for_field=False, force_input=False,
                camera_frames=0, model_api=False, robot_output=False, body_controller="not_present",
                profiles=calibrations, predictions=rows, frozen_predictions=frozen,
                window_processing_ms=percentile(r["prediction"]["elapsed_ms"] for r in rows),
                independent_contact_scoring=verdict, independent_task_acceptance=None, timed_accepted=None)
