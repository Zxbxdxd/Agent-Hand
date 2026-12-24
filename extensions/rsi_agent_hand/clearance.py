"""Finite sensor-bound worktop for planted transfers, without activating a bracing palm."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .common import require


def tabletop_geometry(table,pelvis):
    """Only sensor points form the footprint. Outside this hull coverage is unknown."""
    from rsi_metatron.tabletop_assist import observed_edge
    top=np.asarray(table.top)
    if top.ndim!=2 or top.shape[0]<8 or top.shape[1]!=3 or not np.isfinite(top).all():return None
    try:
        edge,out=observed_edge(top,table.height,pelvis)
        footprint=ConvexHull(top[:,:2])
    except (ValueError,QhullError,FloatingPointError):
        return None
    along=np.array([-out[1],out[0]])
    project=(top[:,:2]-edge)@np.stack([out,along]).T
    return dict(edge_xy_world_m=edge.tolist(),outward_world_xy=out.tolist(),height_m=float(table.height),
            extent_m=np.vstack((project.min(0),project.max(0))).tolist(),source=table.source,
            footprint_xy=top[footprint.vertices,:2].tolist(),vertices=int(len(top)))


def clearance_xyz(points,basis,edge,lower,upper,height):
    """Signed conservative clearance to the finite oriented box under observed points.

    Positive is outside. This permits escape from the near face or any measured
    end. No infinite vertical slab is introduced beyond the observed footprint.
    """
    xy=(points[:,:2]-edge)@basis.T
    gaps=np.column_stack((xy-upper,lower-xy,points[:,2]-height))
    maximum=gaps.max(axis=1)
    i=int(maximum.argmin())
    return float(maximum[i]),points[i],int(gaps[i].argmax())


class Desk:
    def __init__(self,geo):
        self.source=geo
        self.height=geo["height_m"]
        self.edge=np.array(geo["edge_xy_world_m"],float)
        x,y=geo["outward_world_xy"]
        self.basis=np.array([[x,y],[-y,x]])
        self.lower,self.upper=np.asarray(geo["extent_m"])
        self.normals=np.r_[np.c_[self.basis,np.zeros(2)],np.c_[-self.basis,np.zeros(2)],[[0.,0.,1.]]]
        self.hull=ConvexHull(np.asarray(geo["footprint_xy"])).equations
        require(np.isclose(x*x+y*y,1.) and np.isfinite(self.edge).all() and np.isfinite(self.height)
                and np.all(self.upper>self.lower),"invalid_surface_geometry","source_mismatch")

    def test(self,pts):
        d,point,k=clearance_xyz(pts,self.basis,self.edge,self.lower,self.upper,self.height)
        return d,point,self.normals[k]

    def covered(self,xy,tolerance=.002):
        return bool((self.hull[:,:2]@xy+self.hull[:,2]).max()<=tolerance)


def active_table(c):
    if c:
        for item in c.get("evidence",{}).get("approach_surfaces",[]):
            if item.get("observation_id")==c["binding"]["observation_id"] and item.get("footprint"):
                return Desk(item["footprint"])


def configure(solver,c):
    """Attach visible geometry to the existing differential IK envelope.

    No privileged fixture IDs or poses are queried. The two hand target modes
    and the base posture search are unaffected.
    """
    import mujoco as mj
    if c is None or solver.surface or getattr(solver,"observed_desk",None):return
    desk=active_table(c)
    if desk is None:return
    m=solver.model
    solver.observed_desk=desk
    solver.arm_meshes=[]
    for g in np.flatnonzero(m.geom_contype):
        if m.geom_type[g]!=mj.mjtGeom.mjGEOM_MESH:continue
        body=m.geom_bodyid[g]
        name=m.body(body).name
        if not name.startswith("robot_1/") or name.startswith("robot_1/revo2_"):continue
        if not name.endswith(("_hip_roll_link","_hip_yaw_link","torso_link","_shoulder_roll_link",
                     "_shoulder_yaw_link","_elbow_link","_wrist_roll_link","_wrist_pitch_link","_wrist_yaw_link")):continue
        mesh=m.geom_dataid[g]
        i=m.mesh_vertadr[mesh]
        vertices=m.mesh_vert[i:i+m.mesh_vertnum[mesh]].astype(float)
        if len(vertices)>64:
            try:vertices=vertices[ConvexHull(vertices).vertices]
            except QhullError:pass
        clearance=solver.clearance(g,vertices)[0]
        solver.arm_meshes.append((g,body,name,vertices))
        solver.initial_gap[g]=clearance
        solver.envelope.append((g,body,vertices))


def visible_envelope(solver,g,vertices):
    points=vertices@solver.data.geom_xmat[g].reshape(3,3).T+solver.data.geom_xpos[g]
    value,point,normal=solver.observed_desk.test(points)
    # A planning reserve, not a measured calibration tolerance. Keep the
    # solver's original 2 mm envelope term in addition to this offset.
    return value-.014,point,normal


def interpolate_rows(rows):
    # Native planner receipt uses JSON lists, in-process planning uses ndarray.
    rows=np.asarray(rows,dtype=float)
    require(rows.ndim==2 and rows.shape[1]>=7 and np.isfinite(rows).all(),
            "invalid_planned_rows","source_mismatch")
    for i,a in enumerate(rows):
        if i==0:yield i,1.,a;continue
        b=rows[i-1]
        base=Rotation.from_quat(np.roll(b[3:7],-1))
        angle=(Rotation.from_quat(np.roll(a[3:7],-1))*base.inv()).as_rotvec()
        count=max(1,int(np.ceil(max(np.linalg.norm(a[:3]-b[:3])/.008,np.max(abs(a[7:]-b[7:]),initial=0.)/.045,
                                   np.linalg.norm(angle)/.045))))
        for j in range(1,count+1):
            u=j/count
            if j==count:
                yield i,1.,a
            else:
                r=b*(1.-u)+a*u
                r[3:7]=np.roll((Rotation.from_rotvec(u*angle)*base).as_quat(),1)
                yield i,u,r


def trace_envelope(solver,path):
    """Return the worst *actual planned* distance on the final path, not the IK cost."""
    desk=getattr(solver,"observed_desk",None)
    if desk is None:
        return dict(status="unknown",reason="no_bound_edge",coverage_complete=False,
                    clear=None,reason_unchecked=["worktop","unseen_obstacles"])
    q=solver.q0.copy()
    rows=np.asarray(path["q"])
    worst=None
    by_phase={}
    samples=0
    for i,u,row in interpolate_rows(rows):
        q[solver.columns]=row
        solver.data.qpos[:]=q
        solver.kinematics()
        samples+=1
        for g,body,name,vertices in solver.arm_meshes:
            pts=vertices@solver.data.geom_xmat[g].reshape(3,3).T+solver.data.geom_xpos[g]
            distance,p,n=desk.test(pts)
            phase=path["phase"][i]
            if phase not in by_phase or distance<by_phase[phase]["gap_m"]:
                mark=dict(gap_m=distance,body=name,phase=phase,index=i,fraction=u,point_world_m=p.tolist(),
                          measured_footprint=desk.covered(p[:2]))
                by_phase[phase]=mark
                if worst is None or distance<worst["gap_m"]:worst=mark
    if not worst:return dict(status="unknown",clear=None,reason="no_robot_envelope")
    return dict(status="predicted",clear=worst["gap_m"]>=.002,worst=worst,by_phase=by_phase,
            planning_reserve_m=.016,hard_clearance_m=.002,mesh_count=len(solver.arm_meshes),
            samples=samples,coverage_complete=False,source=desk.source["source"],measured_footprint=worst["measured_footprint"],
            assumptions=["convex hull projected into the fitted horizontal bounding rectangle",
                         "solid below registered worktop"],unchecked=["outside_visible_footprint","inter_sample_motion"])
