"""Recheck the exact signed elbow sweep, from all robot knots and native depth."""
from time import monotonic
import numpy as np
from .sealed_sweep import checked
from .elbow import group


def run(root,allow,oven,*,audit=False):
    screen,d,counts,rec,arrays,request=checked(root,allow,oven)
    from rsi_oven2 import palm_geometry as g
    from rsi_oven2.forearm_witness import prove
    ws=screen.p.workspace
    p=screen.p
    t=monotonic()
    results=[]
    for index in range(1,rec["segments"]+1):
        knots=arrays["arm_"+str(index)]
        if index==1:
            screen.robot=request["robot"]
            start=screen.body()
            start[:3]=request["assessed"]["base"][0][3],request["assessed"]["base"][1][3],request["assessed"]["base"][2][3]
            from scipy.spatial.transform import Rotation
            start[3:7]=np.roll(Rotation.from_matrix(np.asarray(request["assessed"]["base"])[:3,:3]).as_quat(),1)
            start[screen.qpos]=request["assessed"]["q"]
            knots=np.vstack((start[arrays["robot_indices"]],knots))
        q=np.repeat(screen.body()[None],len(knots),axis=0)
        q[:,arrays["robot_indices"]]=knots
        for side in ("right","left"):
            key=side+"_elbow_"+str(index)
            boxes=arrays[key+"_boxes"]
            pivot=arrays[key+"_pivot"]
            observed=ws.report(p)
            ws.check(observed,index,side,"elbow",boxes,p.registrations,origin=index==1,pivot_margin=pivot)
            mapped=group(ws,side)
            sample=[]
            for pos in (0,len(q)//2,len(q)-1):
                ws.ik.poses(q[pos])
                value=ws.sample(ws.ik.scratch)[ws.groups[side,"elbow"]]
                sample.append(float(np.max(abs(value-boxes[pos]))))
            proof=prove(mapped,g,side,boxes,q,pivot)
            negatives=[]
            if audit:
                from .sweep_review import current_proof
                from scipy.spatial import cKDTree
                from copy import copy
                sub=copy(ws)
                sub.start=q[0]
                sweep=dict(knots=[None]*(index-1)+[q[int(index==1):]])
                proof=current_proof(sub,sweep,index,side,boxes,pivot,"elbow")
                # Add one synthetic depth return exactly on a CAD vertex, leaving
                # the archived depth cloud and workspace intact. Refusal required.
                m=ws.ik.m
                for row in {0,len(q)//2,len(q)-1}:
                    ws.ik.poses(q[row])
                    fk=ws.ik.scratch
                    for slot in ws.groups[side,"elbow"]:
                        geom=ws.geom_ids[slot]
                        mesh=m.geom_dataid[geom]
                        assert mesh>=0
                        pt=m.mesh_vert[m.mesh_vertadr[mesh]].astype(float)
                        pt=pt@fk.geom_xmat[geom].reshape(3,3).T+fk.geom_xpos[geom]
                        if np.linalg.norm(pt-boxes[row].mean((0,1)))>.18:
                            raise ValueError("elbow FK not populated")
                        sub.tree=cKDTree(np.vstack((ws.tree.data,pt)))
                        reject=current_proof(sub,sweep,index,side,boxes,pivot,"elbow")
                        if not reject or reject["certified"]:
                            raise ValueError("failed contact control")
                        negatives.append(dict(knot=row,geometry=int(geom),certified=reject["certified"],
                                   remaining_mm=reject.get("remaining_mm")))
                assert ws.tree.n==proof.get("points",ws.tree.n)
            results.append(dict(side=side,segment=index,hits=observed["hits"],sampled_discrepancy_m=sample,
                synthetic_controls=negatives,
                 proof=proof,reserve_pass=bool(proof.get("separated") and
                         (proof.get("tests")==0 or proof.get("closest_reserve_mm",0.)>.010))))
    return dict(frame=counts,results=results,elapsed_s=monotonic()-t,physics_steps=0,
           motion_authorized=False,robot_output=False)

def rigorous(root,allow,oven):
    return run(root,allow,oven,audit=True)
