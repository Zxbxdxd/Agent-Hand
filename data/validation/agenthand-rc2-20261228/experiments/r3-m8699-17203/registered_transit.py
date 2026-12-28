"""Negative screening of empty-hand walk references against current CADs.

Transform the measured hand, elbow and wrist with the original stance
markers only. A clean result is never an admission.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation


def first(p,initial,ref):
    from rsi_oven2.palm_geometry import _arc_margin,_pivot_margin,first_hit
    ws=p.workspace
    first=None
    for hand,side in ((3,"left"),(4,"right")):
        rotation=ref.rotations[:,hand]@ref.rotations[0,hand].T
        centers=ref.markers[:,hand]
        angles=Rotation.from_matrix(rotation[:-1].swapaxes(-1,-2)@rotation[1:]).as_rotvec()
        for link in ("hand","forearm","elbow"):
            offsets=initial[ws.groups[side,link]]-centers[0]
            boxes=np.einsum("tij,nbj->tnbi",rotation,offsets)+centers[:,None,None,:]
            margin=np.maximum(_arc_margin(boxes),_pivot_margin(offsets,angles))
            for key,item in p.registrations.items():
                pose=ws._collision_pose(item)
                local=(boxes-pose[:3,3])@pose[:3,:3]
                hit=first_hit(local,item["profile"]["bounds"],margin=margin,terminal=False)
                if hit is not None and (first is None or hit[0]+1<first["tick"]):
                    first=dict(side=side,link=link,obstacle=key,tick=int(hit[0]+1),
                               samples=int(ref.n),source_frame=ws.frame,approval=False)
    return first
