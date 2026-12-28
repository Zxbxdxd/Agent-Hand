"""Attach a risk ordering to an already refused, frame-bound right grasp preview."""
from __future__ import annotations
import numpy as np
from . import view_direction
from .precise_view import Workspace as Certified


MENU=[[-0.017, 0.067, 0.064, -0.49, -0.12, 0.065], [-0.03, 0.072, 0.057, -0.49, -0.12, 0.065], [-0.017, 0.067, 0.064, -0.47, -0.085, 0.235], [-0.03, 0.072, 0.057, -0.46, -0.04, 0.15], [-0.025, 0.082, 0.044, -0.47, -0.13, -0.065], [-0.021, 0.075, 0.047, -0.55, -0.08, 0.025], [-0.042, 0.078, 0.012, -0.47, -0.085, 0.235], [-0.035, 0.085, 0.012, -0.47, -0.085, 0.235], [-0.028, 0.092, 0.011, -0.47, -0.085, 0.235], [-0.038, 0.077, 0.024, -0.47, -0.085, 0.235], [-0.038, 0.077, 0.024, -0.46, -0.16, 0.25], [-0.038, 0.077, 0.024, -0.45, -0.17, 0.245], [-0.038, 0.077, 0.024, -0.48, -0.15, 0.25], [-0.038, 0.077, 0.024, -0.5, -0.12, 0.25], [-0.035, 0.084, 0.013, -0.46, -0.16, 0.25], [-0.035, 0.084, 0.013, -0.45, -0.17, 0.245], [-0.035, 0.084, 0.013, -0.48, -0.15, 0.25], [-0.032, 0.085, 0.01, -0.46, -0.16, 0.25], [-0.032, 0.085, 0.01, -0.45, -0.17, 0.245], [-0.028, 0.092, 0.011, -0.46, -0.16, 0.25], [-0.028, 0.092, 0.011, -0.45, -0.17, 0.245], [-0.028, 0.092, 0.011, -0.48, -0.15, 0.25], [-0.026, 0.087, 0.016, -0.46, -0.16, 0.25], [-0.026, 0.087, 0.016, -0.45, -0.17, 0.245], [-0.026, 0.087, 0.016, -0.48, -0.15, 0.25], [-0.023, 0.091, 0.012, -0.46, -0.16, 0.25], [-0.023, 0.091, 0.012, -0.45, -0.17, 0.245], [-0.023, 0.091, 0.012, -0.48, -0.15, 0.25]]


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
                from . import origin_proof,geometry_projection
                measured=current[0][self.groups['right','hand']]
                hint['origin_conflict']=origin_proof.first(self.visibility,self,'right',measured,geometry_projection)
                if not hint['origin_conflict']:
                    from .occupied_interval import hint as suggest_ray
                    hint['lens_ray']=suggest_ray(self.visibility,current,self.frame,hint['candidate'])
                if 'body_clearance' not in assessment['issues']:
                    from .column_route import advise
                    try:
                        hint['free_height']=advise(self,p,current,hint['candidate'])
                    except (ArithmeticError,ValueError,KeyError,IndexError,np.linalg.LinAlgError) as exc:
                        hint['height_unavailable']=type(exc).__name__
                if not assessment.get('arm_issues') and 'body_clearance' not in assessment['issues']:
                    from .lead_options import options
                    try:
                        hint['alignment']=options(self,p,current,hint['candidate'])
                    except (ValueError,IndexError,KeyError,ArithmeticError,np.linalg.LinAlgError) as exc:
                        hint['alignment_unavailable']=type(exc).__name__
