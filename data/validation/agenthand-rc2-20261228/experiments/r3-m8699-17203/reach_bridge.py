"""V2 local fit behind the public OneCode hand request. No new task arguments."""
from .synthesis import ReachProvider
from .common import Budget
import numpy as np


class Geometry:
    def __init__(self, host, kernel, output, profile):
        self.host=host
        self.profile=profile
        self.engine=ReachProvider(kernel,output,solver_sha256="99f52d1ddd7d89afd6c4837e1e98a392b60aeba6cb1c8c4e45da2aed22fc4be8")
        self.hands=self.engine.hands

    def verify(self, candidate, binding, *, request=None):
        return self.engine.verify(candidate,binding,request=request)

    def generate(self,request,scene):
        side=request["side"]
        span=self.host.walker.native.tracking.span
        i=("left","right").index(side)
        path=[]
        if side==self.profile["side"] and request["object_id"]==self.profile["object_id"]:
            point=np.asarray(scene.binding["world_T_object"],float).copy()
            point[:3,3]+=np.asarray(self.profile["translation_world_m"])
            path.append(point.tolist())
        budget=Budget(request["budget"]["timeout_ms"])
        geometry=dict(wrist_T_palm=self.host.controller.mount[side].tolist(),
                    upper_m=float(span.upper_from_pitch[i]),fore_m=float(span.fore[i]),
                    world_object_path=path,scale_m=self.profile["scale_m"],reserve_m=self.profile["reserve_m"])
        solver=self.engine
        if path and self.profile.get("wrist_preference"):
            from copy import copy
            from .flexion import conditioned
            # Keep the reference engine untouched and share only its signed
            # single-writer registry during this individual fit.
            solver=copy(self.engine)
            solver.fit=conditioned(solver.fit,geometry["wrist_T_palm"],geometry["fore_m"],
                                   **self.profile["wrist_preference"])
        if (path and self.profile.get("silhouette") and
                any("point_object_m" in a for a in request["contact_intent"].get("required",[]))):
            from copy import copy
            from .optical_fit import configured,measured
            from .visibility import exposure_objects
            host=self.host
            ws=host.workspace
            if (host.frame!=scene.binding["observation_id"] or ws.frame!=host.frame or
                    host.latest.get("stale") is not False or host.latest.get("calibration")!="current"):
                raise ValueError("invalid silhouette at solve")
            if ws.bound_masks is None:
                ws.bound_masks=exposure_objects(host.image.parent,ws,host.registrations)
            mask=ws.bound_masks.get(request["object_id"])
            if not mask or mask["frame_id"]!=host.frame or mask["instance_id"]!=scene.binding["instance_id"]:
                raise ValueError("unknown target silhouette")
            from .surface_window import window
            roi,audit=window(ws.visibility,mask['mask'],scene.world,mask['bounds'],reserve=0.009)
            if audit['eligible']<24 or audit['eligible']<.65*audit['input_count']:
                raise ValueError('insufficient bound target support')
            context=measured(ws.visibility,roi,scene.world)
            context[2]['cost_support']=audit
            import json
            with (host.out/'target-support.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(audit,frame_id=host.frame,request=request['object_id']),allow_nan=False)+'\n')

            solver=copy(solver)
            solver.fit=configured(solver.fit,context,**self.profile["silhouette"])
        result=solver.generate(request,scene,budget,**geometry)
        angles=self.profile.get("optical_offsets_deg")
        if (angles and path and result["status"]=="completed" and result["candidates"]
                and budget.remaining()>130 and request["contact_intent"]["role"]=="lift"):
            from .optical_order import extend
            from scipy.spatial.transform import Rotation
            base=np.eye(4)
            base[:3,:3]=Rotation.from_euler("z",scene.pelvis_yaw).as_matrix()
            result=extend(self.engine,self.host,scene,request,geometry,base,np.array(scene.hand_world),
                          result,budget,angles)
        if result["status"]=="budget_exhausted" or not budget.remaining():
            result.update(status="budget_exhausted",candidate_count=0)
            result["candidates"]=[]
        result["solve_ms"]=result.get("elapsed_ms")
        if isinstance(result.get("failures"),dict):
            result["failures"]=[dict(reason=k) for k,count in result["failures"].items() for _ in range(count)]
        result.setdefault("candidates",[])
        return result
