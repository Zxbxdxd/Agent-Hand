"""Attach a risk ordering to an already refused, frame-bound right grasp preview."""
from __future__ import annotations
import numpy as np
from . import view_direction
from .precise_view import Workspace as Certified


MENU=()


class Workspace(Certified):
    def assess(self,p,rows,parts,bindings,assessment):
        current=None
        origin=getattr(p.controller,"_hint_origin",None)
        if (origin and len(rows)==len(parts)==len(bindings)==2 and
                not getattr(p,'executed',None) and getattr(p,'holder',None) is None and
                rows[-1].get("right",{}).get("candidate") and all(
                    "left" not in row and "pelvis_delta_m" not in row for row in rows)):
            self.ik.poses(self.start)
            current=(self.sample(self.ik.scratch),np.asarray(parts[0][-1]["_sweep"][-1]),
                     np.asarray(parts[-1][-1]["_sweep"][-1]),*origin)
        # Endpoints are copies of the ordinary preflight geometry. The risk
        # ranking is evaluated only after the authoritative assessment.
        super().assess(p,rows,parts,bindings,assessment)
        if current and assessment.get("feasible") is False:
            try:
                hint=view_direction.suggestion(self,p,rows,parts,bindings,assessment,current,MENU)
            except (ValueError,KeyError,ArithmeticError,IndexError,np.linalg.LinAlgError) as exc:
                hint=None
                assessment["environment"]["ranking_unavailable"]=type(exc).__name__
            if hint:
                assessment["environment"]["empty_reference"]=hint
