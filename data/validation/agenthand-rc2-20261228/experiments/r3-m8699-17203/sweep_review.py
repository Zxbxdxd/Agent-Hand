"""Same-path evidence for bound bimanual candidate previews and their prechecks.

All data are planner products in the measured robot frame. The live controller,
plant pose arrays, contact forces, and independent evaluator are not read.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np

from rsi_oven2.probe import Workspace as Original
from rsi_oven2 import palm_geometry as kernel
from rsi_oven2.forearm_witness import prove


def known_candidate(rows,bindings):
    if not rows or len(rows)!=len(bindings):return False
    found=False
    for row,bound in zip(rows,bindings):
        if bound.get("rigid"):return False
        for hand in ("left","right"):
            c=(row.get(hand) or {}).get("candidate")
            if c:
                if bound.get(hand,{}).get("candidate")!=c:return False
                found=True
    return found


def array_hash(data):
    return hashlib.sha256(np.ascontiguousarray(data,dtype="<f8").tobytes()).hexdigest()


def robot_indices(model,root):
    # Only kinematic robot joints and its free root. Never serialize the
    # unfiltered planning buffer (which can include other DOF placeholders).
    ids=[]
    for joint in np.flatnonzero(model.body_rootid[model.jnt_bodyid]==root):
        start=int(model.jnt_qposadr[joint])
        stop=int(model.jnt_qposadr[joint+1]) if joint+1<model.njnt else int(model.nq)
        if stop-start not in (1,4,7) or start<0 or stop>model.nq:raise ValueError("unexpected joint width")
        ids.extend(range(start,stop))
    slots=np.array(ids,dtype=int)
    if len(slots)!=len(set(ids)) or not 36<=len(slots)<=96:
        raise ValueError("robot joint inventory")
    return slots


def current_proof(ws,context,segment,side,boxes,pivot,link='forearm'):
    steps=context["knots"][segment-1]
    if steps is None or pivot is None or len(steps)<2:return None
    states=np.vstack([ws.start,*steps]) if segment==1 else np.stack(steps)
    if len(states)!=len(boxes) or not np.isfinite(states).all():return None
    if link=="forearm":
        shape=ws
    elif link=="elbow":
        from .elbow import group
        from rsi_oven2.forearm_witness import joint_bow
        shape=group(ws,side)
        # Charge the extra numerical allowance to the entire swept hull
        # before its point lookup. Never shrink a pivot or joint bound.
        pivot=np.maximum(np.maximum(joint_bow(shape,side,states),kernel._arc_margin(boxes)),pivot)+.00001
    else:raise ValueError("unsupported articulated link")
    evaluated=prove(shape,kernel,side,boxes,states,pivot)
    # Retain the original 3 mm plus 10 micrometres of numerical reserve for
    # the expanded domain. An unresolved, empty or ill-conditioned proof
    # cannot suppress a positive broad-phase result.
    reserve=evaluated.get("closest_reserve_mm")
    audited=bool(evaluated.get("separated") is True and
                 evaluated.get("padding_mm")==3. and
                 evaluated.get("points")==ws.tree.n and evaluated.get("intervals")==len(boxes)-1 and
                 (reserve is None and evaluated.get("tests")==0 or
                  isinstance(reserve,(float,int)) and np.isfinite(reserve) and reserve>.010))
    return dict(evaluated,link=link,certified=audited,minimum_extra_mm=.010,boxes_sha256=array_hash(boxes))


class Workspace(Original):
    def assess(self,p,rows,parts,bindings,assessment):
        enabled=known_candidate(rows,bindings)
        self.capture_plan=None
        if enabled and self.frame==p.frame and p.latest.get("stale") is False:
            idx=robot_indices(self.ik.m,self.ik.root)
            entry=dict(call=len(p.commands)+1,frame=p.frame,phase="planned_reference_only",
                 motion_authorized=False,controller_written=False,segments=len(rows),has_live_scene=False)
            memory=int(getattr(self,"trace_bytes",0))
            arrays=dict(robot_indices=idx)
            for pos,part in enumerate(parts):
                knots=part[-1].get("_arm_knots")
                if knots is None:
                    raise ValueError("missing preflight reference")
                projected=np.stack(knots)[:,idx]
                if not np.isfinite(projected).all():raise ValueError("invalid planned robot reference")
                arrays["arm_"+str(pos+1)]=projected
            self.capture_plan=(entry,arrays)
        try:
            super().assess(p,rows,parts,bindings,assessment)
            if self.capture_plan:
                entry,arrays=self.capture_plan
                count=1+int(getattr(self,"trace_counter",0))
                self.trace_counter=count
                entry.update(index=count,feasible=bool(assessment["feasible"]),issues=assessment["issues"],
                    arrays={k:{"shape":list(v.shape),"sha256":array_hash(v)} for k,v in arrays.items()})
                total=sum(v.nbytes for v in arrays.values())
                # High-volume evidence stays inside the reservation on A4.
                if memory+total<40*2**20:
                    name="robot-sweep-%04d.npz"%count
                    with (Path(p.out)/name).open("xb") as stream:
                        np.savez(stream,**arrays)
                    entry["file"]=name
                    self.trace_bytes=memory+total
                else:
                    entry["deferred"]="evidence_volume"
                with (Path(p.out)/"sweep-certificate.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps(entry,allow_nan=False,sort_keys=True)+"\n")
        finally:
            self.capture_plan=None

    def check(self,report,segment,side,link,boxes,objects,**options):
        ctx=self.active_review
        enabled=ctx is not None and getattr(self,"capture_plan",None) is not None
        if not enabled or link not in ("hand","forearm","elbow"):
            return super().check(report,segment,side,link,boxes,objects,**options)
        name=f"{side}_{link}_{segment}"
        data,record=self.capture_plan
        record[name+"_boxes"]=np.asarray(boxes)
        extra=options.get("pivot_margin")
        if extra is not None:record[name+"_pivot"]=np.asarray(extra)
        if link=="hand" and options.get("finger_margin") is not None:
            record[name+"_fingers"]=np.asarray(options["finger_margin"]())
        if (link not in ("forearm","elbow") or report.get("stale") or not report.get("checked") or not self.frame or
                self.frame!=report.get("frame_id") or ctx["host"].latest.get("calibration")!="current"):
            return super().check(report,segment,side,link,boxes,objects,**options)
        broad=dict(report,hits=[],first_depth=[])
        super().check(broad,segment,side,link,boxes,objects,**options)
        conflict=[h for h in broad["hits"] if h.get("obstacle")=="depth"]
        proof=None
        if conflict:
            try:
                proof=current_proof(self,ctx,segment,side,boxes,extra,link)
            except (ValueError,KeyError,IndexError,ArithmeticError,TypeError,np.linalg.LinAlgError) as exc:
                proof=dict(certified=False,error=str(exc)[:130])
            item=dict(version="bound-"+link+"-depth/1",frame_id=self.frame,stage=link,link=link,side=side,
                    segment=segment,original=conflict,certificate=proof,witness=broad["first_depth"],
                    motion_authorized=False)
            ctx["evidence"].append(item)
            data.setdefault("certificates",[]).append(item)
        for h in broad["hits"]:
            if h.get("obstacle")!="depth" or not proof or proof.get("certified") is not True:
                report["hits"].append(h)
        if broad["first_depth"]:report.setdefault("first_depth",[]).extend(broad["first_depth"])
