"""Check a nominal free movement using its measured start and commanded fingers.

For proposal ranking only. Neither the contact fingers nor the actual native
trajectory, original clearance checks or preflight review is changed here.
"""
import numpy as np


def estimate(hand,readings,palm,observed):
    measured=np.asarray(readings["encoder_rad"])
    commanded=np.asarray(readings["command_rad"])
    if (measured.shape!=(6,) or measured.shape!=commanded.shape or
            not np.isfinite(commanded-measured).all() or np.max(abs(commanded))>.15 or
            np.max(abs(commanded-measured))>.085):
        raise ValueError("not a verified free opening")
    trial=dict(fk=np.asarray(palm),encoder_rad=measured,command_rad=commanded)
    ref=hand.world(trial,source="encoder_rad")
    new=hand.world(trial,source="command_rad")
    if (new.shape!=observed.shape or ref.shape!=observed.shape or not np.isfinite(new).all()
        or not np.isfinite(ref).all() or not np.isfinite(observed).all()
        or np.max(np.abs(ref-observed))>.00015):
        raise ValueError("unknown measured hand")
    return new


def check(ws,initial,base,palm,vec,bend,commanded):
    from .free_sweep_rank import poses
    from functools import partial
    from rsi_oven2.palm_geometry import depth_hit,_arc_margin
    if ws.tree is None or not ws.tree.n:raise ValueError("no measured obstacles")
    origin=np.asarray(palm)[:3,3]
    samples=poses(np.asarray(base),origin,np.asarray(vec),bend=bend)
    if samples is None:return None
    centers,rot=samples
    raw=initial[ws.groups["right","hand"]]
    relative=commanded-origin
    cloud=np.einsum("ijk,abk->iabj",rot.as_matrix(),relative)+centers[:,None,None,:]
    volume=np.concatenate((raw[None],cloud))
    phase=np.r_[0.,(rot[1:]*rot[:-1].inv()).magnitude()]
    bound=np.maximum(_arc_margin(volume),phase[:,None]**2*np.linalg.norm(relative,axis=-1).max(1)/8.)+.00001
    if not np.isfinite(volume).all() or not np.isfinite(bound).all():raise ValueError("invalid pose")
    hit=depth_hit(volume,ws.tree,margin=bound,refine=True,mesh_gap=partial(ws._mesh_gap,"right","hand"))
    return dict(samples=len(cloud),measured_origins=1,clear=hit is None,role="advice",
             hit=list(map(int,hit)) if hit is not None else None,permission=False)

def from_request(ws,host,parts,palm,initial):
    # Both opening sources come from the very same original preflight.
    # No additional sense() call or new exposure is allowed.
    from rsi_oven2.entry_geometry import HandCloud
    if (not ws.frame or ws.frame!=host.frame or host.latest.get("stale") is not False
            or host.latest.get("calibration")!="current" or len(parts)!=2
            or getattr(host,"executed",None) or getattr(host,"holder",None) is not None):
        raise ValueError("unbound hand request")
    h=host.host.hands["right"]
    samples=dict(encoder_rad=ws.start[h.qadr[h.active_rows]],
                 command_rad=h.profile.vector(parts[0][1]["right"]))
    cloud=HandCloud(host.solver.hands["right"],ws)
    return estimate(cloud,samples,palm,initial[ws.groups["right","hand"]])
