"""Read-only separation proof for measured depth vs articulated forearm CAD.
No sample is removed from the original scene. No actuation or task verdict.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation

PAD=.003
EPS=1e-10


def joint_bow(ws,side,states):
    """For each vertex a sum of rotated offsets has acceleration <= R*(sum of angles)^2.
    Chord error for a twice differentiable path is at most max acceleration / 8.
    """
    m=ws.ik.m
    states=np.asarray(states,dtype=float)
    root=ws.ik.root
    if (states.ndim!=2 or states.shape[1]!=m.nq or len(states)<2
            or not np.isfinite(states).all() or m.body_jntnum[root]!=1):
        raise ValueError('invalid FK knots')
    rid=int(m.body_jntadr[root])
    if int(m.jnt_type[rid])!=0:
        raise ValueError('free root required')
    at=int(m.jnt_qposadr[rid])
    quats=states[:,at+3:at+7]
    if np.max(abs(np.linalg.norm(quats,axis=1)-1.))>1e-6:
        raise ValueError('bad rotation')
    rotations=Rotation.from_quat(np.roll(quats,-1,axis=1))
    base_turn=(rotations[1:]*rotations[:-1].inv()).magnitude()
    columns=[]
    for idx in ws.groups[side,'forearm']:
        slot=ws.links[idx]
        length=float(np.max(np.linalg.norm(ws.vertices[slot],axis=1)))
        turn=base_turn.copy()
        body=int(ws.body[slot])
        while body!=root:
            if not body:
                raise ValueError('non-robot geometry')
            length+=float(np.linalg.norm(m.body_pos[body]))
            for n in range(m.body_jntnum[body]):
                joint=int(m.body_jntadr[body])+n
                if m.jnt_type[joint]!=3:
                    raise ValueError('joint not a revolute hinge')
                turn+=np.abs(np.diff(states[:,m.jnt_qposadr[joint]]))
                length+=2.*float(np.linalg.norm(m.jnt_pos[joint]))
            body=int(m.body_parentid[body])
        if np.max(turn)>.5 or np.max(length)>2.:
            raise ValueError('unsupported span')
        columns.append(length*turn**2/8.)
    return np.stack(columns,axis=1)


def prove(ws,kernel,side,boxes,states,margin):
    """Conservative broad phase for all points followed by fixed-axis interval proofs."""
    if side not in ('left','right') or ws.tree is None or not ws.tree.n:
        raise ValueError('no measured depth')
    samples=np.asarray(boxes,dtype=float)
    bow=joint_bow(ws,side,states)
    if (samples.shape!=(len(states),bow.shape[1],8,3) or margin.shape!=bow.shape
            or not np.isfinite(margin).all() or not np.isfinite(samples).all() or np.min(margin)<0):
        raise ValueError('invalid interval')
    bound=np.maximum(np.maximum(margin,kernel._arc_margin(samples)),bow)+PAD+EPS
    lo,hi=kernel.sweep_bounds(samples,bound)
    centers=(lo+hi)*.5
    radius=np.max(hi-centers,axis=2)
    count=ws.tree.query_ball_point(centers,radius+EPS,p=np.inf,return_length=True)
    checks=0
    closest=math.inf
    mesh_checks=0
    for tick,j in np.argwhere(count>0):
        tick=int(tick)
        j=int(j)
        ids=ws.tree.query_ball_point(centers[tick,j],radius[tick,j]+EPS,p=np.inf)
        points=ws.tree.data[ids]
        points=points[kernel.overlap(lo[tick,j],hi[tick,j],points,points)]
        if not len(points):
            continue
        ends=samples[tick:tick+2,j]
        axis=kernel._axis_gap(ends,points)
        if not np.isfinite(axis).all():
            raise ValueError('invalid separating direction')
        for k in np.flatnonzero(axis<=bound[tick,j]):
            mesh_checks+=1
            val=ws._mesh_gap(side,'forearm',j,ends,points[k])
            if np.isfinite(val):
                axis[k]=max(axis[k],val)
        checks+=len(points)
        closest=min(closest,float(axis.min()-bound[tick,j]))
        if closest<=0:
            return dict(separated=False,blocking_interval=tick,box=j,remaining_mm=1000*closest,
                        tests=checks,mesh_checks=mesh_checks,motion_authorized=False)
    return dict(separated=True,intervals=len(bound),links=bound.shape[1],tests=checks,
                mesh_checks=mesh_checks,points=int(ws.tree.n),closest_reserve_mm=None if not checks else 1000*closest,
                maximum_joint_bow_mm=1000*float(bow.max()),padding_mm=1000*PAD,motion_authorized=False)
