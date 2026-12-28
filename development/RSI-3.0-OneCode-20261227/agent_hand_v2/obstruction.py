"""Unloaded, settled-position calibration of *obstruction only*. No grip or load claim."""
from .common import check, digest, evidence, vec
from .feedback import _digits, _ordered
import numpy as np


def fit_still_unloaded(profile, records, config):
    """Read only known unloaded, already submitted records. No environmental labels accepted."""
    check(len(records) >= 3 and len({w["series"] for w in records}) == len(records), "independent_windows")
    errors = []
    for w in records:
        rows, gaps = _ordered(w, profile)
        evidence(not gaps, "feedback_gap")
        for row in rows:
            cmd = w["commands"].get(row["command_ref"])
            evidence(cmd and cmd["submitted"] and cmd["write"] == "confirmed" and cmd["delivered"] and
                     cmd["side"] == profile["side"] and cmd["clock"] == w["sync"]["paired_clock"]
                     and cmd["drive_names"] == profile["drive_names"] and row["validity"] == "valid"
                     and cmd["direction"] == "closing" and set(cmd["speed_rad_s"]) == {0.},
                     "unverified_calibration")
            evidence(row["paired_ns"]-cmd["sent_ns"] == config["pair_delay_ns"], "delay_mismatch")
            errors.append(vec(cmd["sent_rad"], 6)-vec(row["measured_rad"], 6))
    # This distribution describes the unloaded actuator, never a denoised object position.
    avg = np.median(np.asarray(errors), axis=0)
    spread = np.max(np.abs(np.asarray(errors)-avg), axis=0)
    enter = np.maximum(config["minimum_threshold_rad"], 3*spread)
    return dict(version="settled-encoder-baseline/1", side=profile["side"],
                profile_sha256=profile["profile_sha256"], training=digest(records), config=config,
                baseline_rad=avg.tolist(), noise_max_rad=spread.tolist(), enter_rad=enter.tolist(),
                exit_rad=(enter*config["off_ratio"]).tolist(), samples=len(errors), domain="simulation")


def predict_still(window, profile, calibration, budget):
    """Same per-drive residual code as inspect_grip. Never accepts plant contacts, pose or judge."""
    check(calibration["profile_sha256"] == profile["profile_sha256"] and
          calibration["side"] == window["side"] == profile["side"] and
          calibration["domain"] == "simulation", "calibration_mismatch", "stale_binding")
    rows, gaps = _ordered(window, profile)
    evidence(not gaps, "feedback_gap")
    cfg = calibration["config"]
    model = dict(profile, dynamic=dict(closing=dict(delay_ns=[cfg["pair_delay_ns"]]*6,
                 speed_min=[0.]*6, speed_max=[0.]*6, baseline_rad=calibration["baseline_rad"])))
    evidence(all(c["direction"]=="closing" for c in window["commands"].values()), "direction_uncovered")
    rules = dict(limit_rad=cfg["limit_margin_rad"], min_contact_ns=cfg["min_contact_ns"],
                 enter_rad=calibration["enter_rad"], exit_rad=calibration["exit_rad"])
    missing = set()
    _, _, axes, seq, _ = _digits(rows, dict(window, expected_digits=[], digit_gaps_m={}),
                                  model, rules, missing, budget)
    budget.require()
    flags = {}
    for digit, names in profile["digits"].items():
        present = [axes.get(k, {}).get("blocked") for k in names]
        flags[digit] = True if True in present else None if None in present else False
    return dict(blocked=flags, missing=sorted(missing), residual_rad={k:v["residual_rad"] for k,v in axes.items()},
                measured_force_N=None, grip="unknown", release_verified=None, motion_authorized=False,
                last_submission=seq, **budget.receipt())
