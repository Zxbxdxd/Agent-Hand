"""Sample the planned whole-arm sweep against live registered CAD, including a raised rim.

The report is advisory. A reconstructed geometric clearance is not proof of contact
or its absence. Collision mesh points come exclusively from the robot model.
"""
from pathlib import Path

import numpy as np

from .common import require
from .clearance import interpolate_rows
from .geometry import Surface
from .placement_binding import registrations


def neighbors(session):
    out=[]
    unknown=[]
    root=Path(session.runtime_directory).resolve()
    for key,view in registrations(session).items():
        if not key.isidentifier():
            unknown.append(key)
            continue
        fixture=root/"registered"/key/"shape.obj"
        if not fixture.is_file():
            unknown.append(key)
            continue
        require(fixture.resolve().is_relative_to(root),"unregistered_mesh_path","source_mismatch")
        surface=Surface.read(fixture,view["identity"]["mesh_sha256"])
        out.append((key,view["observation_id"],surface,np.array(view["world_T_object"])))
    return out,unknown


def vertices(model):
    """Bound per-frame work while retaining axial extrema of every robot link."""
    import mujoco as mj
    from .geometry import directions
    names=[]
    ids=[]
    clouds=[]
    orientation=np.vstack([directions(72),np.eye(3),-np.eye(3)])
    for i in range(model.ngeom):
        name=model.body(model.geom_bodyid[i]).name
        if (not name.startswith("robot_1/") or not model.geom_contype[i] or not any(
            k in name for k in ("revo2_","wrist","shoulder","torso","elbow"))):continue
        if model.geom_type[i]!=mj.mjtGeom.mjGEOM_MESH:continue
        mesh=model.geom_dataid[i]
        first=model.mesh_vertadr[mesh]
        cloud=model.mesh_vert[first:first+model.mesh_vertnum[mesh]].astype(float)
        if len(cloud)>96:cloud=cloud[np.unique((cloud@orientation.T).argmax(0))]
        names.extend([name]*len(cloud))
        ids.extend([i]*len(cloud))
        clouds.append(cloud)
    if not ids:return None
    return names,np.asarray(ids),np.vstack(clouds)


def nearby(surface,transform,pts,margin):
    p=(pts-transform[:3,3])@transform[:3,:3]
    lo,hi=surface.bounds
    idx=np.flatnonzero(((lo-margin<p)&(p<hi+margin)).all(axis=1))
    if len(idx)==0:return None
    gaps,_=surface.sdf(p[idx])
    i=int(np.argmin(gaps))
    return float(gaps[i]),int(idx[i])


def show_clearance(session,planner,path,*,reserve_m=.010):
    """Bound time by culling at a 3 cm extent before each exact surface query."""
    geometry,unknown=neighbors(session)
    robot=vertices(planner.model) if geometry else None
    if robot is None:return dict(status="unknown",clear=None,missing=unknown,
            reason="no_registered_neighbor_or_arm",complete=False)
    names,ids,cloud=robot
    q=planner.q0.copy()
    data=planner.data
    hand=session.hands[planner.side]
    phases=path["phase"]
    start=int(path["lower_index"])
    opened=int(path.get("palm_unload_index",start))
    end_idx=max(start+1,opened+1)
    trial=0;worst=None;by_phase={}
    src=q[hand.qadr].copy()
    end=hand.profile.expand(hand.profile.lower)
    for i,f,row in interpolate_rows(path["q"]):
        q[planner.columns]=row
        if i>start:
            opening=float(np.clip((i-1.+f-start)/(end_idx-start),0.,1.))
            q[hand.qadr]=src+opening*(end-src)
        planner.state(q)
        points=data.geom_xpos[ids]+np.einsum("nij,nj->ni",data.geom_xmat[ids].reshape(-1,3,3),cloud)
        trial+=1
        for key,oid,s,T in geometry:
            nearest=nearby(s,T,points,.03)
            if nearest is None:continue
            gap,j=nearest
            phase=phases[i]
            if phase not in by_phase or gap<by_phase[phase]["gap_m"]:
                info=dict(gap_m=gap,phase=phase,sample=i,fraction=f,body=names[j],
                     point_world_m=points[j].tolist(),object_id=key,observation_id=oid,shape_model=s.kind)
                by_phase[phase]=info
                if worst is None or gap<worst["gap_m"]:worst=info
    value=worst["gap_m"] if worst else None
    clear=value is None or value>=reserve_m
    return dict(status="predicted" if clear else "low_clearance",clear=bool(clear),reserve_m=reserve_m,
        worst=worst,samples=trial,by_phase=by_phase,missing=unknown,complete=False,measured=None,
        registered=[dict(object_id=k,observation_id=v) for k,v,_,_ in geometry],
        limitations=["sampled robot mesh vertices","unseen surfaces","nominal finger interpolation",
                      "static registrations","no joint tracking error model"],
        recommendation="consider_alternative_yaw_or_raise_approach" if not clear else None)
