"""Strict optical narrow phase for a bound, known robot-hand sweep.

Use the native raster unchanged. On a broad-phase coverage gap only, test
the actual link hulls. There are no free-space exemptions for target, self,
contact, payload, missing ranges, raster holes, other hands, or occlusion.
"""
from __future__ import annotations
from time import monotonic
from copy import deepcopy
from . import geometry_projection
from . import block_bounds
from .sweep_review import Workspace as Recorded
from rsi_oven2.palm_geometry import _box_axes


class VerifyOnce:
    def __init__(self,prior,ws,side,segment,boxes,deadline):
        self.prior=prior
        self.ws=ws
        self.side=side
        self.segment=segment
        self.boxes=boxes
        self.done=False
        self.evidence=None
        self.deadline=deadline

    def __getattr__(self,name):
        return getattr(self.prior,name)

    def gap(self,boxes,pad,*,measured=None):
        raw=self.prior.gap(boxes,pad,measured=measured)
        if self.done or self.boxes is not boxes:return raw
        self.done=True
        if raw is None or raw.get("reason") not in ("foreground_depth","self_occluded","outside_fov"):
            return raw
        verdict=block_bounds.checked(self.ws,self.prior,self.side,boxes,pad,deadline=self.deadline,
                                      projection=geometry_projection,axis=_box_axes)
        from .occupied_interval import review
        verdict=review(self.ws,self.prior,self.side,self.segment,boxes,pad,measured,verdict,
                       geometry_projection,_box_axes,self.deadline)
        self.evidence=dict(side=self.side,segment=self.segment,broad=deepcopy(raw),certificate=verdict,
                   stage="optical_bound",frame_id=self.ws.frame,motion_authorized=False)
        # Only an exhaustive proof can conclude that the broad rectangle
        # contained no shadowed material. No reliance on a previous approval.
        if (verdict.get("certified") is True and verdict["checked"]==verdict["total"]
            and verdict["checked"]==(len(boxes)-1)*boxes.shape[1] and not verdict["self_exemption"]
            and not verdict["candidate_exemption"] and verdict["unknown_is_obstacle"]):
            return None
        return raw


class Workspace(Recorded):
    def assess(self,p,rows,parts,bindings,assessment):
        self.check_limit=monotonic()+2.25
        try:
            return super().assess(p,rows,parts,bindings,assessment)
        finally:
            self.check_limit=None

    def check(self,report,segment,side,link,boxes,objects,**options):
        ctx=self.active_review
        bound=getattr(self,"capture_plan",None)
        if (ctx is None or bound is None or link!="hand" or self.visibility is None or self.visibility.error or
                getattr(self,"check_limit",None) is None or not self.frame or self.frame!=report.get("frame_id")
                or report.get("stale") is not False or not report["checked"] or
                ctx["host"].latest.get("calibration")!="current" or
                ctx["host"].latest.get("stale") is not False):
            return super().check(report,segment,side,link,boxes,objects,**options)
        original=self.visibility
        stage=VerifyOnce(original,self,side,segment,boxes,self.check_limit)
        self.visibility=stage
        try:
            result=super().check(report,segment,side,link,boxes,objects,**options)
        finally:
            self.visibility=original
        if stage.evidence:
            item=stage.evidence
            ctx["evidence"].append(item)
            bound[0].setdefault("optical",[]).append(item)
        return result
