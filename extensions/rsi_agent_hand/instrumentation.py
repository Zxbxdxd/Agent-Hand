"""Evaluation-only instrumentation. Never placed in an observation or a prompt."""

import numpy as np


def capture_sample(s):
    import mujoco

    d=s.data;m=s.model
    # Aggregate all active constraints by body pair; include tangential force
    # in the vertical resultant. Do not infer force from penetration.
    acc={};details=[]
    target_bodies={mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,b) for b in s.scene.get("roles",{}).values() if isinstance(b,str)}
    q=np.empty(6)
    for k,c in enumerate(d.contact):
        if c.efc_address<0:continue
        mujoco.mj_contactForce(m,d,k,q)
        if q[0]<=1e-7:continue
        a,b=[int(m.geom_bodyid[i]) for i in c.geom]
        normal_dz=float(c.frame[2])
        vertical=float(q[:3]@c.frame.reshape(3,3)[:,2])
        if a in target_bodies or b in target_bodies:
            details.append([m.body(a).name,m.body(b).name,m.geom(c.geom1).name,m.geom(c.geom2).name,
                            float(q[0]),normal_dz,vertical,int(m.body_weldid[a]),int(m.body_weldid[b])])
        if b<a:a,b=b,a;vertical=-vertical;normal_dz=-normal_dz
        r=acc.setdefault((a,b),[0.,0.,0.,0.,0])
        r[0]+=float(q[0]);r[1]+=vertical;r[2]+=normal_dz*float(q[0])
        r[3]=max(-float(c.dist),r[3]);r[4]+=1
    # Name the body, so unnamed geoms and palm contacts cannot disappear.
    forces=[[m.body(a).name,m.body(b).name,*r] for (a,b),r in sorted(acc.items())]
    hands={}
    for side,h in s.hands.items():
        hands[side]=dict(target_rad=h.state['target'].tolist(),command_rad=h.state['command'].tolist(),
                         measured_rad=d.qpos[h.qadr].tolist(),world_T_hand=s.hand_tf(side).tolist())
    objects={}
    for key,name in s.scene.get("roles",{}).items():
        if not isinstance(name,str):continue
        i=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,name)
        if i<0:continue
        objects[key]=dict(body=name,p=d.xpos[i].tolist(),wxyz=d.xquat[i].tolist())
    torso=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'robot_1/torso_link')
    return dict(hands=hands,roles=objects,contacts=forces,load_contacts=details,
            torso_up_cos=float(d.xmat[torso,8]) if torso>=0 else None,
            selected=getattr(s,'candidate_reference',None),active=getattr(s,'active_side',None))


class PhysicalAudit:
    """Piggyback on MAIN's trace, which is already paired with state and rollback."""

    def record_frame(self):
        n=len(self.trace_observations)
        try:
            return super().record_frame()
        finally:
            if len(self.trace_observations)==n+1:
                self.trace_observations[-1]["independent_hand_audit"]=capture_sample(self)
