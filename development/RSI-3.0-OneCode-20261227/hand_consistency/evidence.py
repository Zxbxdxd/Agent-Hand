"""Numerical consistency review on closed CAM4 preflight states, no world queries."""
from __future__ import annotations

import numpy as np
from time import perf_counter_ns

from agent_hand_v2.common import check, digest, rigid
from agent_hand_v2.review.baseline import read
from agent_hand_v2.review.solver import install_paths
from agent_hand_v2.review.recorded_scene import mount
from .distance import guarded,interval,REPORT,ROUNDING


def independently_verify(m, row):
    # Project in the two mesh-local frames, with no reuse of the world point cloud.
    n=np.array(row["normal"],dtype=np.longdouble)
    n /= np.sqrt(n @ n)
    bounds=[]
    vertices=[]
    for i,(gid,t) in enumerate(zip(row["geometry_ids"],row["poses"],strict=True)):
        xyz,r=t
        axis=np.asarray(r,dtype=np.longdouble).T @ n
        mesh=m.geom_dataid[gid]
        start=m.mesh_vertadr[mesh]
        v=m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
        points=np.asarray(v,dtype=np.longdouble) @ axis
        bounds.append((np.min(points) if i else np.max(points))+np.asarray(xyz,dtype=np.longdouble)@n)
        vertices.append(v @ np.array(r).T+xyz)
    gap=float(bounds[1]-bounds[0])
    check(abs(gap-row["bound_m"])<1e-9,"bound_reprojection")
    check(not row["proven_outside"] or gap-row["padding_m"]>REPORT,"pruning_margin")
    check(not row.get("bounded_positive") or gap>row["padding_m"]+.0005,"narrow_margin")
    return gap,vertices


def controls(a,b):
    # An explicit point on each hull closer than .25 mm certifies that
    # no support direction can prove a larger separation. Also overlap their interiors.
    from scipy.spatial import ConvexHull
    av=a[ConvexHull(a).vertices]
    bv=b[ConvexHull(b).vertices]
    checks=[]
    for d in (np.array([0.,0.,0.]), np.array([0.,0.,.00025]), np.array([.00499,0.,0.])):
        c=bv+(av[1]+d-bv[2])
        v=interval(av,c)
        check(v is None or v["bound_m"]<=np.linalg.norm(d)+1.e-10,"near contact pruned")
        checks.append(float(np.linalg.norm(d)))
    c=bv+(av.mean(0)-bv.mean(0))
    v=interval(av,c)
    check(v is None or v["bound_m"] <= 1.e-12, "interpenetration pruned")
    return checks+["overlapping_interiors"]


def run(root,allow,oven):
    from .geometry import cad_screen,evaluate
    install_paths(allow,oven)
    mount(root,allow)
    from lab.arm_screen import ReviewedHull
    data=read(root/"fresh.json")
    extra=read(root/"extra.json")
    pose=rigid(data["left_goal"]["xyz"],data["left_goal"]["xyzw"])
    comparisons=[]
    checks=[]
    for native in (True, False):
        screen=cad_screen(root,oven,data,native=native)
        cases=[]
        for i,x in enumerate(data["stages"]):
            for kind in ("measured","cad","frame","initial"):
                cases.append((f"8203-{i}-{kind}",x,data["segments"],pose,kind,
                       data["proposal_origin"] if kind=="frame" else extra["initial"] if kind=="initial" else None,
                       data["worktop"]))
        for i,row in enumerate(extra["earlier"]):
            target=rigid(row["left"]["xyz"],row["left"]["xyzw"])
            cases.append((f"8202-{14+i}",row["robot"],row["segments"],target,"cad",None,extra["worktop"]))
        for label,robot,segments,goal,kind,origin,work in cases:
            screen.edge=work
            bundle=[]
            for use in (False, True):
                hull=guarded(ReviewedHull) if use else ReviewedHull
                screen.planner.hulls=[hull(screen.planner.k,i,[],shoulders=True) for i in (0,1)]
                start=perf_counter_ns()
                out,q=evaluate(screen,robot,segments,goal,kind,origin)
                elapsed=(perf_counter_ns()-start)/1e6
                proofs=[]
                if use:
                    for h in screen.planner.hulls:
                        for row in h.witnesses:
                            key=(row["geometry_ids"],row["poses"])
                            if any(key==t[0] for t in proofs):
                                continue
                            lower,points=independently_verify(screen.model,row)
                            if row["proven_outside"] and len(checks)<4:
                                checks.append(controls(*points))
                            proofs.append((key,dict(verified_m=lower,**row)))
                bundle.append(dict(issues=out["status"],first=out["first"],elapsed_ms=elapsed,
                                   q_hash=out["q_hash"],witnesses=[v[1] for v in proofs[:3]],
                                   witnesses_count=len(proofs), tilt=out["tilt"], wrist=out["wrist"]))
            first,last=bundle
            comparisons.append(dict(native=native,case=label,original=first,certified=last,
                                    trajectory_agrees=first["q_hash"]==last["q_hash"]))
    return dict(scope="measured_origins_robot_only",negative_controls=checks,comparisons=comparisons,
                physics_steps=0,motion_authorized=False,camera_calls=0,simulation_world_queries=0)
