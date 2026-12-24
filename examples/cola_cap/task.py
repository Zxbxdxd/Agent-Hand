"""Local simulation host. The Toolkit should export only sense, observe and command."""

import copy
import hashlib
import json
import re
import uuid
from pathlib import Path

import mujoco as mj
import numpy as np

from .bottle_runtime import CapMechanics
from .control import HandController
from .evaluator import Evaluator, verdict
from .rsi_vision.camera import RGBDCamera
from .rsi_vision.insight9 import checked
from .support_effort import SupportEffort
from .tilt import Monitor

ROOT=Path(__file__).resolve().parent.parent
SIDES=("left","right")
STATE=mj.mjtState.mjSTATE_INTEGRATION

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()

def verify_files(root):
    rows=read(root/"manifest.json")["files"]
    for name,digest in rows.items():
        path=(root/name).resolve()
        if root.resolve() not in path.parents or sha(path)!=digest:
            raise ValueError("invalid asset "+name)

def robot_pose(d,i):
    x=np.eye(4)
    x[:3,:3]=d.xmat[i].reshape(3,3)
    x[:3,3]=d.xpos[i]
    return x

class Host:
    """One task instance per process. No control over any device or release."""
    def __init__(self, folder=ROOT, *, xml=True):
        self.root=Path(folder)
        verify_files(self.root)
        cfg=self.cfg=read(self.root/"runtime.json")
        if not cfg["simulation_only"] or cfg["robot_output"] or cfg["activated"]:
            raise ValueError("unsafe scope")
        checked(cfg["camera"])
        if not xml and mj.__version__!=cfg["mujoco"]:
            raise ValueError("model.mjb requires MuJoCo "+cfg["mujoco"])
        if not xml and sha(self.root/"model.mjb")!=cfg["model_sha256"]:
            raise ValueError("binary asset mismatch")
        m=self.m=(mj.MjModel.from_xml_path(str(self.root/"scene.xml")) if xml else
                  mj.MjModel.from_binary_path(str(self.root/"model.mjb")))
        # The field G1 keeps eight passive limits coupling ankle pitch and roll.
        if (m.nu!=41 or m.nmocap or m.neq!=15 or m.na or m.ntendon!=8 or m.body_gravcomp.any()
            or not np.all(m.wrap_type == mj.mjtWrap.mjWRAP_JOINT)
            or not all("_ankle_" in m.joint(j).name for j in m.wrap_objid)
            or m.opt.timestep!=.0025 or not np.isclose(m.opt.gravity,[0,0,-9.81]).all()
            or not np.all(m.eq_type==mj.mjtEq.mjEQ_JOINT)
            or not all(m.joint(i).name.startswith("robot_1/") for i in m.actuator_trnid[:,0])
            or [m.actuator(i).name for i in range(m.nu)]!=cfg["actuator_order"]):
            raise ValueError("incompatible plant")
        d=self.d=mj.MjData(m)
        mj.mj_resetDataKeyframe(m,d,m.key(cfg["keyframe"]).id)
        self.cap=CapMechanics(m,running=cfg["running_Nm"])
        self.cap.reset(d)
        mj.mj_forward(m,d)
        self.ref=d.qpos.copy()
        self.hands={}
        for s in SIDES:
            h=self.hands[s]=HandController(m,cfg["profiles"][s],"robot_1/revo2_"+s+"/")
            h.set_hand_joints(cfg["initial_hand_joints_rad"][s])
            h.state["command"][:]=h.state["target"]
            np.testing.assert_allclose(d.qpos[h.qadr],h.profile.expand(h.state["command"]),atol=1e-6)
        self.arm=SupportEffort(m,d,np.arange(29),sampled=True)
        self.joints=m.actuator_trnid[:29,0]
        self.palms={s:m.body("robot_1/revo2_"+s+"/"+s+"_hand_base_link").id for s in SIDES}
        self.audit=Evaluator(m,self.cap)
        self.tilt=Monitor(m)
        self.failure=None
        self.camera=None
        self.last_pose=None
        self.captures=0
        self.last_id=self.capture_time=None
        self.states=set()
        self.epoch=0
        self.episode=uuid.uuid4().hex
        self.total_steps=0
        self.checkpoint_key=object()

    def sense(self):
        """Only proprioception and wrist/hand FK. No scene measurement or force."""
        d=self.d
        return dict(time_s=float(d.time),q_rad=d.qpos[self.arm.q].tolist(),
                    dq_rad_s=d.qvel[self.arm.v].tolist(),pelvis_wxyz=d.qpos[3:7].tolist(),
                    hands={s:dict(fk=robot_pose(d,self.palms[s]).tolist(),
                        wrist_fk=robot_pose(d,self.m.body("robot_1/"+s+"_wrist_yaw_link").id).tolist(),
                        shoulder_m=d.body("robot_1/"+s+"_shoulder_pitch_link").xpos.tolist(),
                        command_rad=h.state["command"].tolist(),
                        encoder_rad=(np.rint(d.qpos[h.qadr[h.active_rows]]*2000)/2000).tolist())
                        for s,h in self.hands.items()})

    def observe(self, state):
        """An explicit exposure. Duplicate and stationary requests fail before rendering."""
        if self.failure or not isinstance(state,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",state):
            raise ValueError("invalid operation state")
        q=self.d.qpos[:58].copy()
        if state in self.states or (self.last_pose is not None and
          np.linalg.norm(q[:3]-self.last_pose[:3])<.01 and np.max(abs(q[3:]-self.last_pose[3:]))<.04):
            raise ValueError("one exposure per distinct action state")
        self.states.add(state)
        self.last_pose=q
        self.captures+=1
        if self.camera is None:self.camera=RGBDCamera(self.m,self.cfg["camera"])
        rgb,z,_,meta=self.camera.arrays(self.d)
        self.last_id=f"cola-{self.episode}-{self.epoch}-{self.captures}-{state}"
        self.capture_time=float(self.d.time)
        return dict(observation_id=self.last_id,state=state,
                    rgb=rgb,depth_m=z,camera=meta,robot=self.sense())

    def _advance(self, phase):
        m,d=self.m,self.d
        if d.qfrc_applied.any() or d.xfrc_applied.any() or d.warning.number.any():
            raise RuntimeError("external force or integration warning")
        for name in self.cap.before_step(d):self.audit.event(d,name)
        mj.mj_step(m,d)
        self.total_steps+=1
        if (d.warning.number.any() or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all()
            or d.qpos[2] < self.cfg["floor_z_m"]+.4):
            raise RuntimeError("invalid physics or lost stance")
        self.tilt.sample(d,phase)
        mj.mj_forward(m,d)
        self.audit.sample(m,d)

    def command(self, phase, body_rad, fingers_rad, *, record=None):
        """Apply exactly one requested 20 ms reference through measured support and finger servos."""
        if self.failure:raise RuntimeError("stopped")
        if not isinstance(phase,str) or not phase or not isinstance(fingers_rad,dict) or set(fingers_rad)!=set(SIDES):
            raise ValueError("provide phase and both hands")
        q=np.asarray(body_rad,dtype=float)
        lo,hi=self.m.jnt_range[self.joints].T
        if q.shape!=(29,) or not np.isfinite(q).all() or (q<lo).any() or (q>hi).any():
            raise ValueError("invalid body reference")
        targets={}
        for s,h in self.hands.items():
            targets[s]=h.profile.vector(fingers_rad[s])
        for s,h in self.hands.items():h.set_hand_joints(dict(zip(h.profile.active,targets[s])))
        self.ref[self.arm.q]=q
        try:
            self.arm.update(self.ref)
            for _ in range(8):
                self.d.ctrl[self.arm.a]=self.arm.effort()
                for h in self.hands.values():h.step(self.d,self.m.opt.timestep)
                if record is not None:record.append(self.d.ctrl.copy())
                self._advance(phase)
        except Exception as exc:
            self.failure=str(exc)
            raise
        return self.sense()

    def checkpoint(self):
        """In-process host snapshot, including the passive thread and scoring history."""
        x=np.empty(mj.mj_stateSize(self.m,STATE))
        mj.mj_getState(self.m,self.d,x,STATE)
        return (self.checkpoint_key,x,self.cap.capture(),self.ref.copy(),
                {s:h.capture() for s,h in self.hands.items()},copy.deepcopy(self.audit.stats),
                copy.deepcopy({k:getattr(self.tilt,k) for k in ("peaks","peak_at","previous","count","last","stop")}),
                self.failure,self.last_id,self.capture_time,copy.deepcopy(self.last_pose))

    def restore(self, snapshot):
        # The caller must also restore its Toolkit/cell state. Never refund captures,
        # decision or time budgets. A latched tilt stop cannot be cleared here.
        key,x,thread,ref,hands,stats,tilt,failure,last_id,capture_time,last_pose=snapshot
        if key is not self.checkpoint_key or self.tilt.stop or self.failure or failure:
            raise ValueError("invalid checkpoint or stopped episode")
        mj.mj_setState(self.m,self.d,x,STATE)
        self.cap.restore(self.d,thread)
        self.ref=ref.copy()
        for s,h in self.hands.items():h.restore(hands[s])
        self.audit.stats=copy.deepcopy(stats)
        for k,v in tilt.items():setattr(self.tilt,k,copy.deepcopy(v))
        mj.mj_forward(self.m,self.d)
        self.epoch+=1
        self.last_id,self.capture_time=last_id,capture_time
        self.last_pose=copy.deepcopy(last_pose)
        return self.sense()

    def report(self):
        """Private audit result. Separate from the Toolkit and frozen acceptance."""
        stats=copy.deepcopy(self.audit.stats)
        gates=verdict(stats,self.cap.stage=="free")
        gates["plant_ok"]=not self.failure and not self.tilt.stop
        return dict(scope="host_physics_only",physical_success=all(gates.values()),
            checks=gates,failure=self.failure,stats=stats,simulated_s=float(self.d.time),
            total_physics_s=self.total_steps*self.m.opt.timestep,
            captures=self.captures,restores=self.epoch,peak_tilt_deg=dict(self.tilt.peaks),
            timed_accepted=None,method_verified=None,robot_output=False)

    def close(self):
        if self.camera is not None:
            self.camera.close()
            self.camera=None

