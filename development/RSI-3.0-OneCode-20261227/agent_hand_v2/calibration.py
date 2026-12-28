"""Read-only Revo2 geometry and calibration. No serial access, output or calibration motions."""
from __future__ import annotations

import json
import numpy as np

from . import SIDES, DIGITS
from .common import bound, check, clone, digest, evidence, number, pose, vec

DEVICE_KEYS = ("side", "device_id", "hardware", "firmware", "maintenance_epoch",
               "model_sha256", "profile_sha256", "drive_names", "device_order")
ORDER = (1, 0, 2, 3, 4, 5)
PROFILE = "revo2-evidence-profile/2"


def geometry_profile(raw):
    """Read the deployed B74 hand profile without claiming a particular physical device."""
    side, names = raw["side"], raw["active_joints"]
    expected = [side+"_thumb_metacarpal_joint", *[side+"_"+k+"_proximal_joint" for k in DIGITS]]
    check(side in SIDES and names == expected, "drive_order")
    check(digest({k: v for k, v in raw.items() if k != "profile_sha256"}) == raw["profile_sha256"],
          "profile_digest")
    joints = raw["joints"]
    digits = {k: [name for name in names if name.startswith(side+"_"+k+"_")] for k in DIGITS}
    return dict(schema=PROFILE, side=side, profile_sha256=raw["profile_sha256"],
                model_sha256=raw["model_sha256"], drive_names=names, digits=digits,
                joint_limits={k: [v["lower"], v["upper"]] for k, v in joints.items()},
                coupling={k: clone(v["mimic"]) for k, v in joints.items() if "mimic" in v},
                lower_rad=[joints[k]["lower"] for k in names], upper_rad=[joints[k]["upper"] for k in names],
                max_speed_rad_s=[joints[k]["velocity"] for k in names],
                device_order=[names[i] for i in ORDER], qualified=False, domain="geometry_only",
                missing=["device_identity", "calibration", "dynamic_baseline", "extrinsics"])


def limits(p, joints):
    """Check active and passive joint limits, including cross-drive effects."""
    names = p["drive_names"]
    check(set(joints) == set(names), "drive_order")
    expanded = {key: number(joints[key]) for key in names}
    for joint, coupling in p["coupling"].items():
        expanded[joint] = expanded[coupling["joint"]]*coupling["multiplier"] + coupling["offset"]
    check(set(expanded) == set(p["joint_limits"]), "incomplete_coupling")
    margins = {}
    for key, value in expanded.items():
        lo, hi = p["joint_limits"][key]
        margins[key] = min(value-lo, hi-value)
        check(margins[key] >= -1e-8, "coupled_drive_conflict" if key not in names else "drive_limit",
              drive=key, margin=margins[key], unit="rad")
    return expanded, margins


def device_match(profile, installed):
    for k in DEVICE_KEYS:
        bound(k in profile and k in installed and profile[k] == installed[k], "device_mismatch_"+k)
    check(installed["device_id"] and not installed["device_id"].startswith(("/dev/", "tty")),
          "permanent_id_required")
    names = profile["drive_names"]
    check(len(set(names)) == len(names) == 6 and profile["device_order"] == [names[i] for i in ORDER],
          "drive_order")


def read_profile(path, expected_sha, installed, now_ns, *, domain):
    """Read an immutable envelope, requiring the deployment's independent payload digest."""
    row = json.loads(path.read_bytes())
    check(set(row) == {"sha256", "profile"} and digest(row["profile"]) == expected_sha == row["sha256"],
          "calibration_digest", "stale_binding")
    profile = row["profile"]
    validate_profile(profile, installed, now_ns, domain=domain)
    return profile


def validate_profile(p, installed, now_ns, *, domain):
    check(p["schema"] == PROFILE and domain in ("fixture", "simulation", "field"), "profile_version")
    device_match(p, installed)
    bound(p["domain"] == domain, "calibration_domain")
    bound(p["generated_ns"] <= now_ns < p["valid_until_ns"], "calibration_expired")
    evidence(p.get("qualified") is True and p.get("validation", {}).get("passed") is True,
             "baseline_invalid")
    for k in ("wrist_T_palm", "palm_T_marker"):
        pose(p["geometry"][k])
    for name in DIGITS:
        vec(p["geometry"]["contact_regions_m"][name])
    check(set(p["geometry"]["contact_regions_m"]) == set(DIGITS), "finger_geometry")
    for key in ("zero_rad", "span_rad", "lower_rad", "upper_rad", "max_speed_rad_s"):
        vec(p[key], 6)
    check(all(abs(v)>1e-8 for v in p["span_rad"]), "degenerate_span")
    for state in ("opening", "closing"):
        group = p["dynamic"][state]
        for key in ("baseline_rad", "noise_rad", "delay_ns", "speed_min", "speed_max"):
            vec(group[key], 6)
        check(all(v >= 0 for v in group["noise_rad"] + group["delay_ns"] + group["speed_min"])
              and all(x <= y for x, y in zip(group["speed_min"], group["speed_max"])), "bad_dynamics")
    return digest(p)


def to_radians(p, normalized, *, order):
    """Offline audit of an input transform. Values outside measured travel are rejected."""
    bound(order == p["device_order"], "device_order")
    x = vec(normalized, 6)[list(ORDER)]
    check(np.all((x >= 0) & (x <= 1)), "normalized_range")
    check(np.all((x >= p["valid_low"]) & (x <= p["valid_high"])), "uncovered_travel")
    rad = p["zero_rad"] + x * p["span_rad"]
    limits(p, dict(zip(p["drive_names"], rad.tolist())))
    return rad.tolist()


def inverse_audit(p, joints):
    """Round-trip metrology only. Conversion to device packets belongs to the adapter."""
    limits(p, joints)
    x = (vec([joints[k] for k in p["drive_names"]], 6) - p["zero_rad"]) / p["span_rad"]
    check(np.all((x >= np.array(p["valid_low"])-1e-10) & (x <= np.array(p["valid_high"])+1e-10)),
          "uncovered_travel")
    return x[list(ORDER)].tolist()


def _samples(records, p, ids):
    groups = {d: [] for d in ("opening", "closing")}
    for r in records:
        check(r["sample_ref"] not in ids, "sample_reused")
        ids.add(r["sample_ref"])
        bound(r["device_id"] == p["device_id"] and r["side"] == p["side"]
              and r["drive_names"] == p["drive_names"] and r["device_order"] == p["device_order"],
              "sample_identity")
        check(r["unloaded"] is True and r["write"] == "confirmed" and r["direction"] in groups,
              "unverified_sample")
        x = vec(r["normalized"], 6)[list(ORDER)]
        y = vec(r["reference_rad"], 6)
        residual = vec(r["sent_rad"], 6) - vec(r["measured_rad"], 6)
        check(type(r["sent_ns"]) is int and r["sent_ns"] >= 0
              and all(type(t) is int for t in r["response_ns"]), "invalid_native_time")
        latency = vec([t-r["sent_ns"] for t in r["response_ns"]], 6)
        speed = vec(r["speed_rad_s"], 6)
        check(np.all((x >= 0) & (x <= 1)) and np.all(latency >= 0) and
              np.all((speed >= 0) & (speed <= p["max_speed_rad_s"])), "sample_range")
        limits(p, dict(zip(p["drive_names"], y.tolist())))
        groups[r["direction"]].append([x, y, residual, latency, speed])
    evidence(all(len(rows) >= 3 for rows in groups.values()), "insufficient_calibration_samples")
    return {k: np.stack(v) for k, v in groups.items()}


def _stats(x):
    return dict(p50=np.percentile(x, 50, axis=0).tolist(), p95=np.percentile(x, 95, axis=0).tolist(),
                maximum=np.max(x, axis=0).tolist())


def geometry_error(geometry, independent):
    """Independent landmark and transform checks. Do not infer field extrinsics from CAD."""
    check(geometry["order"] == "xyzw" and independent["order"] == "xyzw", "quaternion_order")
    from .common import angle, inv
    distance = []
    angles = []
    for name in ("wrist_T_palm", "palm_T_marker"):
        delta = inv(pose(geometry[name])) @ pose(independent[name])
        distance.append(float(np.linalg.norm(delta[:3, 3])))
        angles.append(angle(delta))
    for k in (*DIGITS, "housing"):
        group = "housing_m" if k == "housing" else "contact_regions_m"
        a = geometry[group] if k == "housing" else geometry[group][k]
        b = independent[group] if k == "housing" else independent[group][k]
        distance.append(float(np.linalg.norm(vec(a)-vec(b))))
    return max(distance), max(angles)


def fit(base, identity, train, validation, geometry, reference, config):
    """Fit from existing, unloaded, externally labelled samples. No default field thresholds."""
    p = clone(base)
    for k in ("device_id", "hardware", "firmware", "maintenance_epoch"):
        p[k] = identity[k]
    device_match(p, identity)
    check(config["domain"] in ("fixture", "simulation", "field") and config["source"]
          and config["calibration_version"] and config["generated_ns"] < config["valid_until_ns"],
          "calibration_provenance")
    check(geometry["source_ref"] != reference["source_ref"] and
          geometry["side"] == reference["side"] == p["side"], "independent_geometry_required")
    seen = set()
    a, b = _samples(train, p, seen), _samples(validation, p, seen)
    all_train = np.concatenate(list(a.values()))
    x, y = all_train[:, 0], all_train[:, 1]
    center = x - x.mean(axis=0)
    variance = (center**2).sum(axis=0)
    evidence(np.all(variance > 1e-8), "degenerate_span")
    span = (center * (y-y.mean(axis=0))).sum(axis=0) / variance
    zero = y.mean(axis=0) - x.mean(axis=0)*span
    check(np.all(np.abs(span) > 1e-8), "degenerate_span")
    direction = np.sign(span).astype(int).tolist()
    check(direction == config["directions"], "drive_direction")
    report, dynamic = {}, {}
    failures = []
    lo, hi = x.min(axis=0), x.max(axis=0)
    if not np.all(hi-lo >= number(config["minimum_travel"], 0, 1)):
        failures.append("travel")
    for name in ("opening", "closing"):
        rows = a[name]
        baseline = np.median(rows[:, 2], axis=0)
        delay = np.median(rows[:, 3], axis=0).astype(int)
        speed = rows[:, 4]
        noise = np.max(np.abs(rows[:, 2]-baseline), axis=0)
        dynamic[name] = dict(baseline_rad=baseline.tolist(), noise_rad=noise.tolist(),
                             delay_ns=delay.tolist(), speed_min=speed.min(axis=0).tolist(),
                             speed_max=speed.max(axis=0).tolist())
        test = b[name]
        metrics = dict(mapping_rad=np.abs(zero+test[:, 0]*span-test[:, 1]),
                       residual_rad=np.abs(test[:, 2]-baseline), latency_ns=np.abs(test[:, 3]-delay))
        report[name] = {k: _stats(v) for k, v in metrics.items()}
        for key, values in metrics.items():
            if np.max(values) > number(config["limits"][key], 0):
                failures.append(name+"_"+key)
        if np.any((test[:, 0] < lo) | (test[:, 0] > hi) |
                  (test[:, 4] < speed.min(axis=0)) | (test[:, 4] > speed.max(axis=0))):
            failures.append(name+"_uncovered_range")
    geo_m, geo_rad = geometry_error(geometry, reference)
    for key, value in (("geometry_m", geo_m), ("geometry_rad", geo_rad)):
        if value > number(config["limits"][key], 0):
            failures.append(key)
    p.update(domain=config["domain"], geometry=clone(geometry), zero_rad=zero.tolist(),
             span_rad=span.tolist(), valid_low=lo.tolist(), valid_high=hi.tolist(),
             directions=direction, dynamic=dynamic, hysteresis_rad=(
                 np.array(dynamic["closing"]["baseline_rad"])-dynamic["opening"]["baseline_rad"]).tolist(),
             calibration_version=config["calibration_version"], generated_ns=config["generated_ns"],
             valid_until_ns=config["valid_until_ns"], previous=config.get("previous"),
             source=config["source"], qualified=not failures, missing=failures,
             validation=dict(passed=not failures, train_n=len(train), validation_n=len(validation),
                             train_digest=digest(train), validation_digest=digest(validation),
                             config=clone(config), independent_geometry=digest(reference),
                             worst_distance_m=geo_m, worst_angle_rad=geo_rad, errors=report))
    return dict(sha256=digest(p), profile=p)
