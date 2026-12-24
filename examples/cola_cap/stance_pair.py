"""Simultaneous two-ankle and two-wrist IK, numerical preview only.
The input and output are reference configurations. This never mutates simulation data.
"""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R

SIDES=('left','right')
def _R(q):return R.from_quat(np.roll(q,-1)).as_matrix()
def _ang(a,b):return R.from_matrix(a@b.T).as_rotvec()
def _tf(data,b):
    return data.xpos[b].copy(),data.xmat[b].reshape(3,3).copy()
def _interp(a,b,u):
    return a[0]+u*(b[0]-a[0]),R.from_rotvec(u*_ang(b[1],a[1])).as_matrix()@a[1]
def _bounded(H,g,lo,hi):
    n=len(g)
    y=np.clip(np.zeros(n),lo,hi)
    if mj.mju_boxQP(y,np.empty((n,n+7)),None,H,g,lo,hi)<0:
        raise RuntimeError('coupled_reach_solver_failed')
    return y
class StancePair:
    def __init__(self,m):
        self.m=m
        self.scratch=mj.MjData(m)
        self.root=m.body('robot_1/pelvis').id
        self.torso=m.body('robot_1/torso_link').id
        j=m.body_jntadr[self.root]
        self.rq=int(m.jnt_qposadr[j]);self.rv=int(m.jnt_dofadr[j])
        names=[m.joint(i).name or '' for i in range(m.njnt)]
        joints=[i for i,name in enumerate(names)if name.startswith('robot_1/') and name.count('/')==1 and m.jnt_type[i]==mj.mjtJoint.mjJNT_HINGE]
        assert len(joints)==29
        self.q=m.jnt_qposadr[joints]
        self.V=np.r_[self.rv:self.rv+6,m.jnt_dofadr[joints]]
        self.feet=[m.body('robot_1/'+s+'_ankle_roll_link').id for s in SIDES]
        self.wrists=[m.body('robot_1/'+s+'_wrist_yaw_link').id for s in SIDES]
        self.lo,self.hi=m.jnt_range[joints].T.copy()
        self.lo+=.025;self.hi-=.025
        for k,i in enumerate(joints):
            if 'elbow_joint' in names[i]:self.hi[k]=min(self.hi[k],1.55)
        self.cap=np.r_[np.full(3,.017),np.full(3,.045),np.full(len(joints),.090)]
        self.jp=np.zeros((3,m.nv));self.jr=self.jp.copy()
        self.dv=np.zeros(m.nv)
    def poses(self,y):
        k=self.scratch;k.qpos[:]=y
        mj.mj_kinematics(self.m,k);mj.mj_comPos(self.m,k)
        return [_tf(k,i) for i in self.feet+self.wrists]
    def solve(self,seed,feet,wrists,pelvis,*,prior=None,iterations=45,lock=False,tracking=False,com_target=None):
        m=self.m;k=self.scratch
        self.poses(seed)
        start=seed if prior is None else prior
        rq=self.rq;V=self.V;span=slice(rq,rq+3)
        xp=np.array([a[0][:2] for a in feet]).mean(0)
        fwd=np.array([a[1][:2,0] for a in feet]).mean(0)
        fwd/=max(1e-10,np.linalg.norm(fwd))
        center=xp+.024*fwd
        rest=np.r_[np.full(3,.115),np.full(3,.015),np.full(len(self.q),.0045)]
        rest[2]=.095
        if tracking:
            rest[0:3]=[.18,.18,.24];rest[3:6]=.14;rest[6:]=.044
            if com_target is not None:center=np.array(com_target)
        if lock:rest[3:6]=2.5
        for it in range(iterations):
            y=k.qpos
            mj.mj_differentiatePos(m,self.dv,1.,y,start)
            prop=self.dv[V];prop[:3]=np.array(pelvis)-y[span]
            a=[np.diag(rest)];b=[rest*prop]
            # Both planted ankles and their rotations are holonomic reference constraints.
            for j,(body,target) in enumerate(zip(self.feet+self.wrists,feet+wrists)):
                p,t=_tf(k,body)
                wpos,wrot=(14.,2.7) if j<2 else (1.4,.17)
                mj.mj_jacBody(m,k,self.jp,self.jr,body)
                a.extend([wpos*self.jp[:,V],wrot*self.jr[:,V]])
                b.extend([wpos*(target[0]-p),wrot*_ang(target[1],t)])
            mj.mj_jacSubtreeCom(m,k,self.jp,self.root)
            # Keep the projected center of mass inside the middle part of the stance.
            x=center-k.subtree_com[self.root,:2]
            for axis,distance in ((fwd,.026),(np.array([-fwd[1],fwd[0]]),.044)):
                dx=axis@x
                a.append(.60*axis[None]@self.jp[:2,V])
                b.append([.60*dx])
                if abs(dx)>distance:
                    a.append(5.*axis[None]@self.jp[:2,V])
                    b.append([5.*(dx-np.sign(dx)*distance)])
            rot_vec=_ang(_R(y[rq+3:rq+7]),np.eye(3))
            rot_vec[2]=0.
            amount=np.linalg.norm(rot_vec)
            if amount>.84:
                mj.mj_jacBody(m,k,self.jp,self.jr,self.root)
                a.append((rot_vec/amount)[None]@self.jr[:,V]);b.append([.84-amount])
            j=self.q
            A=np.vstack(a);B=np.concatenate(b)
            lo=np.maximum(-self.cap,np.r_[np.full(6,-np.inf),self.lo-y[j]])
            hi=np.minimum(self.cap,np.r_[np.full(6,np.inf),self.hi-y[j]])
            hi=np.maximum(hi,lo)
            delta=_bounded(A.T@A+.00025*np.eye(len(V)),-A.T@B,lo,hi)
            self.dv.fill(0);self.dv[V]=delta
            mj.mj_integratePos(m,y,self.dv,1.)
            mj.mj_kinematics(m,k);mj.mj_comPos(m,k)
            if np.max(np.abs(delta))<2.e-5:break
        pe=[];ae=[]
        for body,target in zip(self.feet+self.wrists,feet+wrists):
            p,t=_tf(k,body);pe.append(float(np.linalg.norm(p-target[0])));ae.append(float(np.linalg.norm(_ang(target[1],t))))
        return k.qpos.copy(),dict(ankle_error_m=pe[:2],ankle_error_rad=ae[:2],wrist_error_m=pe[2:],wrist_error_rad=ae[2:],
            pelvis_m=y[span].copy().tolist(),com_delta_m=(k.subtree_com[self.root,:2]-center).tolist(),iterations=it+1,
            tilt_deg=float(np.degrees(np.arccos(np.clip(k.xmat[self.torso,8],-1.,1.)))))
