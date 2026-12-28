"""A second, independently requested approach with raised empty palms.

Reuses the installed five-point interpolation and requests no gait changes.
Only a current calibrated cup/support registration and the measured empty
hands can supply a reference. The original complete stance sweep follows.
"""
from __future__ import annotations
import numpy as np

from .transit import for_approach as first_leg,project,triplet


def for_approach(host,reference):
    initial,receipt=first_leg(host,reference)
    if receipt is not None or reference.held or reference.mode!="walk" or not reference.transfers:
        return initial,receipt
    view=host.view or {}
    edge=view.get('findings',{}).get('worktop')
    if not edge:
        return initial,receipt
    obs=host.latest or {}
    item=host.registrations.get("cup") or {}
    if (not host.frame or view.get("id")!=host.frame or obs.get("frame_id")!=host.frame or
            obs.get("stale") is not False or obs.get("calibration")!="current" or
            item.get("source")!="sam3_wapr_rgbd" or item.get("pose_source")!="current" or
            item.get("frame_id")!=host.frame or item.get("observation_id")!=host.frame or
            edge.get("frame_id")!=host.frame or edge.get("observation_id")!=host.frame or
            "cup" in obs.get("invalidated",{}) or edge.get("object_id")!="cup"):
        raise ValueError("unconfirmed second leg")
    state=host.sense()
    base=np.asarray(state["base_T"],float)
    local=base[:3,:3].T@(np.asarray(item["world_T_object"])[:3,3]-base[:3,3])
    if not (.455<=local[0]<=.795 and abs(local[1])<.27):
        return initial,receipt
    hands=state["hands"]
    for palm in hands.values():
        f=np.asarray(palm["command_rad"],float)
        g=np.asarray(palm["encoder_rad"],float)
        h=np.asarray(palm["fk"])[2,3]-base[2,3]
        if not (f.shape==g.shape==(6,) and np.isfinite(f-g).all() and np.max(abs(f-g))<=.085 and
                np.max(abs(f))<=.15 and h>.11):
            raise ValueError("need two open, raised hands")
    if edge.get("source")!="same_frame_top_and_front" or not .08<edge["cup_setback_m"]<.32:
        raise ValueError("need measured front edge")
    from rsi_sim2real.metatron_walk import DT
    ref,binding=project(reference,hands,host.transit_palms,DT)
    if triplet(reference)!=triplet(ref) or ref.held or ref.n!=reference.n:
        raise ValueError("body changed")
    binding.update(frame_id=host.frame,observation_id=edge["observation_id"],leg="approach_registered_edge")
    return ref,binding
