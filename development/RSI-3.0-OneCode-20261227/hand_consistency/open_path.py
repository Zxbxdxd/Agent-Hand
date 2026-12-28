"""Version-bound pregrasp hypotheses. This is not an approval or a contact override."""
from __future__ import annotations

import math
import numpy as np


def propose(raw,side,registration,offer,result):
    """A viable free approach still lacks the full body, visibility and contact verdict."""
    limits=set(result.get("reasons",()))
    if (not offer or not limits or not limits.issubset({"visibility_unverified","check_contact_part"})
            or result.get("status")!="screened_out" or side!="right"
            or raw.get("side")!=side or registration.get("cad")!="cup"):
        return None
    evidence=result.get("features") or {}
    min_gap=min(float(offer["table_gap_m"]),float(evidence.get("minimum_support_m") or 0.))
    turn=float(evidence.get("wrist_turn_deg",math.inf))
    if not (min_gap>=.003 and turn<100 and 0.<evidence.get("max_wrist_fraction",2.)<=1.):
        return None
    bound=raw["binding"]
    if (bound["identity"]["frame_id"]!=registration["frame_id"] or
            any(bound.get(k)!=registration[k] for k in ("observation_id","frame_id","object_id","instance_id"))):
        raise ValueError("entry binding changed")
    xyz=np.asarray(offer["xyz"])
    xyzw=np.asarray(offer["xyzw"])
    if (xyz.shape!=(3,) or xyzw.shape!=(4,) or not np.isfinite(xyz).all()
            or abs(np.linalg.norm(xyzw)-1.)>1.e-5 or not np.isfinite(xyzw).all()
            or not result.get("path_sha256")):
        raise ValueError("invalid open proposal")
    return dict(schema="agent-hand-open/1",status="needs_original_preview",side=side,
                candidate=raw["id"],source="registered_contact_search",reference="candidate_pregrasp",
                xyz=xyz.tolist(),xyzw=xyzw.tolist(),table_gap_m=min_gap,wrist_turn_deg=turn,
                unresolved=sorted(limits),path_sha256=result["path_sha256"],motion_authorized=False,
                full_preview_required=True,**{k:registration[k] for k in
                       ("observation_id","frame_id","object_id","instance_id")})
