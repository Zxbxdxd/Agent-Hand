"""Rebuild paired checks at the two recorded robot origins without executing motion.

The world remains frozen at the single archive registration. No merge of
camera values, real scene variables or controller-internal state is used.
"""
from __future__ import annotations
from copy import deepcopy
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation
from .sensors import bind
from .precheck import sha
from .transport import read
from agent_hand_v2.common import check
from agent_hand_v2.review.recorded_scene import assess
from agent_hand_v2.review.solver import arms


def pair(d):
    out=[]
    for a,b in zip(d["paired"],d["paired"][1:]):
        if (a["operation"]=="preview" and b["operation"]=="recheck" and a["feasible"] and
               a["call"]+1==b["call"] and a["request_sha256"]==b["request_sha256"] and
               a["action"]==b["action"] and a["frame"]==b["frame"]==d["identity"]["frame_id"]
               and a["requested"]==b["requested"]):out.append([a,b])
    check(len(out)==1,"no unique pair")
    return out[0]


def snapshot(source):
    state=deepcopy(source["robot"])
    state.update(q_rad=source["q"],base_T=source["base"],time_s=source["time_s"])
    for key,hand in state["hands"].items():
        hand.update(fk=source["fk"][key],wrist_fk=source["wrist_fk"][key],encoder_rad=source["finger_read"][key])
    return state


class Replay:
    def __init__(self,root,allow,oven):
        self.screen,self.data,self.counts,self.provider,self.upper,self.fore,_=bind(root,allow,oven)
        self.earlier,self.later=pair(self.data)
        self.robot=read(root/"robot-only.json")
        self.axes=read(root/"oven-static-axes.json")
        self.planner=p=self.screen.planner
        self.raw_plan=p.plan
        self.raw_path=p._path
        self.calls=[]
    def evaluate(self,source,rows,*,method=None):
        s=self.screen
        p=self.planner
        p._path=self.raw_path
        state=s.robot=snapshot(source)
        current=source.get("planning_input")
        if current and current.get("finger_start") is not None:
            state["finger_origin"]=deepcopy(current["finger_start"])
        origins={k:np.array(m)for k,m in source["held_goals"].items()}
        for key,m in source["mounts"].items():s.mounts[key]=np.array(m)
        anchor=arms(dict(robot=state),self.robot,self.axes)
        calls=[]
        self.calls=calls
        self.verified_wrist=None
        def path(*args,**kw):
            parts=self.raw_path(*args,**kw)
            report=[]
            for part in parts:
                n=part[-1]
                summary=dict(duration=n["duration"],samples=len(part[5]),reference=sha(part[5]),
                      minimum=n["robot_gap_under_5mm"],wrist=n["max_position_error_mm"],
                      tilt=n["max_tilt_deg"],peak=n.get("peak_speed_ratio"),
                      extras={k:v for k,v in n.items() if isinstance(v,(int,float,str)) and k not in ("label","score")})
                report.append(summary)
            calls.append((kw.get("guarded"),report,[np.array(part[-1]["_arm_knots"])[:,s.qpos] for part in parts]))
            expected=source["body_samples"]
            if getattr(self,"keep_wrists",False) and len(report)==len(expected) and all(
                    trial["reference"]==sealed["trajectory"] and trial["samples"]==sealed["knot_count"]
                    for trial,sealed in zip(report,expected)):
                self.verified_wrist=deepcopy([part[5]for part in parts])
            return parts
        p._path=path
        p.plan=method or self.raw_plan
        try:
            result=assess(s,deepcopy(rows),self.provider,None,anchor,self.upper,self.fore,origins=origins)
            report={k:result[k]for k in ("issues","feasible","motion_type","clearance_mm","wrist_mm","tilt_margin_deg","separation","hits")}
        except (RuntimeError,ValueError) as exc:report=dict(error=str(exc),feasible=False)
        finally:
            p.plan=self.raw_plan
            p._path=self.raw_path
        report["branches"]=[dict(guarded=x,segments=y)for x,y,_ in calls]
        expected=source["body_samples"]
        report["matches_reference"]=any(len(seq)==len(expected) and
             all(r["reference"]==origin["trajectory"] for r,origin in zip(seq,expected))for _,seq,_ in calls)
        report["operation"]=source["operation"]
        report["sealed"]=[dict(count=r["knot_count"],gap=r["robot_gap_mm"],duration=r["duration_s"])for r in expected]
        return report


def run(root,allow,oven):
    case=Replay(root,allow,oven)
    before,after=case.earlier,case.later
    t=monotonic()
    samples=[]
    for label,src in (("preview",before),("recheck",after)):
        row=case.evaluate(src,src["requested"])
        samples.append(dict(row,changed=label))
    for changed in (("base",),("q",),("finger_read",),("q","base"),("q","base","fk","wrist_fk","finger_read")):
        if monotonic()-t>144:break
        mod=deepcopy(before)
        for k in changed:mod[k]=after[k]
        if "fk" not in changed and set(changed)&{"base","q"}:
            # Recompute both wrist transforms from the hypothesized
            # robot coordinates. Do not reuse an inconsistent transform.
            scr=case.screen
            scr.robot=snapshot(mod)
            wrists=scr.planner.k.poses(scr.body())[2:]
            for side,(location,R) in zip(("left","right"),wrists):
                w=np.eye(4)
                w[:3,3]=location
                w[:3,:3]=R
                mod["wrist_fk"][side]=w.tolist()
                mod["fk"][side]=(w@mod["mounts"][side]).tolist()
        row=case.evaluate(mod,mod["requested"])
        samples.append(dict(row,changed=list(changed)))
    return dict(frame=case.counts,comparison=samples,elapsed_s=monotonic()-t,
       same_request=before["request_sha256"],scope="paired_robot_planning_only",
       motion_authorized=False,robot_output=False,physics_steps=0)
