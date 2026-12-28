"""Isolated metrology environment. Original MuJoCo articulations, actuators and physics timestep.

No camera, pose estimator, DDS devices, wrench or robot body. Only passive test geometry is added.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np

from .bench_protocol import DESIGN
from ..common import check, digest


def collect(path, profile, hand, side, fraction, blocker, series, *, ratio=.72):
    import mujoco as mj
    from rsi_revo2.control import HandController

    target = hand.profile.lower + fraction*(hand.profile.upper-hand.profile.lower)
    tree = ET.parse(path).getroot()
    if blocker is not None:
        from .. import DIGITS
        hand.fk(target*ratio)
        position = hand.pads()[0][DIGITS.index(blocker)].copy()
        ET.SubElement(tree.find("worldbody"), "geom", type="sphere", name="passive_stop",
                      pos=" ".join(map(str, position)), size=str(DESIGN["stop_radius_m"]))
    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    dt = m.opt.timestep
    check(dt == DESIGN["step_s"] and m.nu == 6 and m.nq == 11 and
          profile["controller"]["physics_hz"]*dt == 1., "unexpected_physical_binding")
    for key in ("actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange", "actuator_forcerange",
                "dof_damping", "dof_armature", "jnt_range"):
        check(np.array_equal(getattr(m,key), getattr(hand.model,key)), "controller_changed")
    d = mj.MjData(m)
    ctrl = HandController(m, profile)
    names = profile["active_joints"]
    stop = m.geom("passive_stop").id if blocker is not None else None
    clock = "sim_step"
    timing = dict(paired_clock=clock, max_gap_ns=DESIGN["max_sample_gap_ms"]*10**6, max_age_ns=5_000_000,
                  max_pair_skew_ns=0)
    samples, commands, sealed = [], {}, []
    ctrl.set_hand_joints(dict(zip(names, target.tolist())))
    count = round(DESIGN["duration_s"]/dt)
    length = round(DESIGN["final_window_ms"]*.001/dt)
    step_ns = round(dt*1e9)
    for j in range(count):
        ctrl.step(d, dt)
        submitted = d.ctrl[ctrl.aids].copy()
        check(np.all(np.isfinite(submitted)) and not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied),
              "invalid_actuation")
        mj.mj_step(m, d)
        check(abs(d.time-(j+1)*dt) < 1e-8 and not np.any(d.warning.number), "unsafe_step")
        if j < count-length-1:
            continue
        state = ctrl.observe_hand(d)
        if j > count-length-1:
            key = "u-"+str(j)
            commands[key] = dict(side=side, drive_names=names, grasp_epoch=series, submitted=True,
                                 submit_seq=j, clock=clock, sent_ns=j*step_ns,
                                 sent_rad=submitted.tolist(), speed_rad_s=(np.abs(submitted-prev)/dt).tolist(),
                                 direction="closing", write="confirmed", delivered=True)
            now = (j+1)*step_ns
            samples.append(dict(hand_profile_ref=profile["profile_sha256"], drive_names=names, sample_seq=j+1,
                           side=side, grasp_epoch=series, source_clock=clock, source_ns=now, paired_ns=now,
                           received_ns=now, source="revo2_joint_observation", command_ref=key,
                           measured_rad=[state["joints_rad"][k] for k in names], validity="valid"))
            # Kept on an independent return path. No contact IDs or forces reach the estimator.
            contact_names = set()
            if stop is not None:
                for pair in d.contact:
                    if stop in (pair.geom1, pair.geom2) and pair.dist <= 0.:
                        gid = pair.geom2 if pair.geom1 == stop else pair.geom1
                        contact_names.add(m.body(int(m.geom_bodyid[gid])).name)
            sealed.append(sorted(contact_names))
        prev = submitted
    record = dict(side=side, series=series, grasp_epoch=series, hand_profile_ref=profile["profile_sha256"],
                  source_clock=clock, source="revo2_joint_observation", sync=timing,
                  commands=commands, samples=samples, now_ns=now)
    return record, sealed, count


def score(rows, labels):
    """No threshold search or re-ranking. Read contacts only after all predictions are frozen."""
    from .. import DIGITS
    totals = dict(tp=0, tn=0, fp=0, fn=0, unknown=0, intermittent=0)
    errors = []
    pairs = []
    for row, contacts in zip(rows, labels, strict=True):
        truth = {}
        for digit in DIGITS:
            present = [any("_"+digit+"_" in name for name in names) for names in contacts]
            label = True if all(present) else False if not any(present) else None
            truth[digit] = label
            predicted = row["prediction"]["blocked"][digit]
            category = ("intermittent" if label is None else "unknown" if predicted is None else
                        "tp" if predicted and label else "tn" if not predicted and not label else
                        "fp" if predicted else "fn")
            totals[category] += 1
            if category not in ("tp", "tn"):
                errors.append(dict(series=row["series"], digit=digit, outcome=category))
        pairs.append(dict(series=row["series"], labels=truth, label_sha256=digest(contacts)))
    def rate(x, y):
        return x/y if y else None
    t = totals
    return dict(counts=t, failures=errors, labels=pairs,
                false_positive_rate=rate(t["fp"],t["tn"]+t["fp"]),
                false_negative_rate=rate(t["fn"],t["tp"]+t["fn"]),
                unknown_fraction=rate(t["unknown"], sum(t.values())-t["intermittent"]))
