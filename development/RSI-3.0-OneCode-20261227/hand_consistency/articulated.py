"""Optimistic reachability probe on a sealed open-hand sweep.

Only explores local changes to the wrist and the six commanded axes. No
warm starts, held approvals or scene geometry outside this measured image.
Even a zero residual here cannot authorize a motor call.
"""
from time import monotonic
from copy import copy
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from .sealed_sweep import checked
from . import rays,columns
from .escape_study import conflicts
from .optical_separation import separate,project


class DigitGeometry:
    def __init__(self,hand,ws,view,boxes,pose,drive):
        self.source=hand
        self.start=drive.copy()
        hand.fk(drive)
        self.eye=(pose[:3,3]-view.sensor[:3,3])@view.sensor[:3,:3]
        self.orientation=view.sensor[:3,:3].T@pose[:3,:3]
        self.links=[]
        self.points=[]
        self.full=[]
        self.kinematics=[]
        self.labels=[]
        for j,box in enumerate(boxes):
            label,xyz=rays.vertices(ws,"right",j,box)
            local=(xyz-pose[:3,3])@pose[:3,:3]
            link=hand.index[label]
            body=hand.bodies[link]
            mapping=hand.data.xmat[body].reshape(3,3)
            frame=(local-hand.data.xpos[body])@mapping
            old=local@self.orientation.T+self.eye
            self.links.append(link)
            self.labels.append(label)
            self.points.append(frame)
            self.full.append(old)
            current=np.full(len(local),link,dtype=int)
            J=self.orientation@hand.position_derivative(local,current)
            it=np.broadcast_to(np.eye(3),(len(local),3,3))
            G=np.cross(it,old[:,None,:]-self.eye).transpose(0,2,1)
            self.kinematics.append(np.concatenate([it,G/.1,J/.06],axis=2))

    def evaluation(self,u):
        phi=u[3:6]/.1
        q=self.start+u[6:]/.06
        self.source.fk(q)
        pose=Rot.from_rotvec(phi).as_matrix()@self.orientation
        changed=[]
        for k,x in zip(self.links,self.points):
            i=self.source.bodies[k]
            local=x@self.source.data.xmat[i].reshape(3,3).T+self.source.data.xpos[i]
            changed.append(local@pose.T+self.eye+u[:3])
        return changed

    def jacobian(self,ix,normals,gap):
        v=self.full[ix]
        support=v@normals.T
        lim=gap[:,None]+support.max(0)[:,None]-support.T
        selection=lim<gap[:,None]+.00035
        jac=np.einsum("ij,kjl->ikl",normals,self.kinematics[ix])
        return jac[selection],lim[selection]


def solve(model,view,anchor,goal,deadline):
    desired=np.r_[goal,np.zeros(9)]
    n=12
    source=model.source
    lower=np.maximum(-.18,source.profile.lower-model.start)*.06
    upper=np.minimum(.18,source.profile.upper-model.start)*.06
    A=[np.eye(n)[6:],-np.eye(n)[6:]]
    b=[upper,-lower]
    trial=desired.copy()
    rows=[]
    for _ in range(8):
        if monotonic()>deadline:break
        future=model.evaluation(trial)
        # Endpoints only, independent of any continuous-time certificate.
        result=conflicts(view,model.full,future,anchor,np.zeros(len(future)))
        rows.append(dict(count=result["count"],length_mm=result.get("length_mm"),
              travel_mm=float(np.linalg.norm(trial[:3])*1000.),angle_deg=float(np.degrees(np.linalg.norm(trial[3:6])/.1)),
              delta_fingers_rad=(trial[6:]/.06).tolist(),
              links={model.labels[i]:len(r) for i,r,x,y in result.get("items",[])}))
        if not result["count"] or not result.get("items"):break
        for i,r,lo,hi in result["items"]:
            axes,gap=separate(model.full[i],r,lo,hi)
            valid=np.flatnonzero(np.isfinite(gap)&(gap>0))
            if not len(valid):continue
            u=valid[np.argsort(gap[valid])]
            unique=u[np.unique(axes[u].round(3),axis=0,return_index=True)[1]]
            jac,limits=model.jacobian(i,axes[unique],gap[unique])
            A.append(jac);b.append(limits*.89)
        shift=project(desired,A,b)
        if np.linalg.norm(shift-trial)<1.e-7:break
        trial=shift
    return rows


def run(root,allow,oven):
    screen,d,frame,rec,stored,query=checked(root,allow,oven)
    ws=screen.p.workspace
    view=ws.visibility
    current=stored["right_hand_1_boxes"]
    pose=np.asarray(query["assessed"]["fk"]["right"])
    q=np.asarray(query["robot"]["hands"]["right"]["command_rad"])
    from rsi_agent_hand.hand import Hand
    source=Hand(allow/"hands","right")
    model=DigitGeometry(source,ws,view,current[1],pose,q)
    start=monotonic()
    anchors=columns.opening_grid(view,current[0])
    v=copy(view);v.sensor=np.eye(4)
    results=[]
    for move in ((.002,-.004,-.006),(-.004,-.003,-.005),(0.,0.,-.007),(.004,.003,-.005),
              (-.005,.003,-.004),(-.008,.0,.0),(.0,-.012,-.005),(.01,-.004,-.008)):
        if monotonic()>start+156.:break
        hist=solve(model,v,anchors,move,start+160.)
        results.append(dict(desired=move,iterations=hist))
    return dict(frame=frame,proposals=results,elapsed_s=monotonic()-start,no_motion=True,
            continuous_verified=False,optimistic=True,robot_output=False,physics_steps=0)
