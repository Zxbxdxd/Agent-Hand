"""Rank direct and bent wrist hypotheses against the present depth cloud.

Only estimates for the unladen right palm. The second hand, IK, actual
control, contact and authorization are all left to the original preflight.
"""
from functools import partial
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation


def poses(base,origin,vec,*,bend):
    move=base[:3,:3]@vec[:3]
    spin=base[:3,:3]@vec[3:]
    u=np.linspace(0.,1.,19)
    if bend:
        first=.47*move+base[:3,:3]@[-.035,-.017,0.]
        if np.linalg.norm(first)>.075 or np.linalg.norm(move-first)>.083:return None
        translation=np.vstack((u[:,None]*first,first+u[1:,None]*(move-first)))
        fraction=np.r_[.31*u,.31+.69*u[1:]]
    else:
        fraction=np.linspace(0.,1.,37)
        translation=fraction[:,None]*move
    rotations=Rotation.from_rotvec(fraction[:,None]*spin)
    return origin+translation,rotations


def measure(ws,initial,base,palm,vec,bend):
    from rsi_oven2.palm_geometry import depth_hit,_arc_margin
    if ws.tree is None or not ws.tree.n:raise ValueError("no measured obstacle cloud")
    H=np.asarray(palm)
    origin=H[:3,3]
    values=poses(np.asarray(base),origin,np.asarray(vec),bend=bend)
    if values is None:return None
    centers,rot=values
    rel=initial[ws.groups["right","hand"]]-origin
    cloud=np.einsum("ijk,abk->iabj",rot.as_matrix(),rel)+centers[:,None,None,:]
    theta=(rot[1:]*rot[:-1].inv()).magnitude()
    pivot=np.linalg.norm(rel,axis=-1).max(1)
    bow=np.maximum(_arc_margin(cloud),theta[:,None]**2*pivot/8.)+.00001
    if not np.isfinite(cloud).all() or not np.isfinite(bow).all():raise ValueError("unknown path")
    hit=depth_hit(cloud,ws.tree,margin=bow,refine=True,mesh_gap=partial(ws._mesh_gap,"right","hand"))
    return dict(samples=len(cloud),hit=None if hit is None else list(map(int,hit)),clear=hit is None)


def attach(ws,initial,base,palm,menu,ranking,deadline):
    for row in ranking:
        if monotonic()>=deadline:break
        if row["nominal_edge_px"]<7. or row["orientation"]<.88:continue
        vector=menu[row["index"]]
        trial=dict(approval=False,frame_id=ws.frame,scope="nominal_unloaded_right",straight=None,bend=None)
        try:
            trial["straight"]=measure(ws,initial,base,palm,vector,False)
            if monotonic()<deadline and .053<=vector[2]<=.065:
                trial["bend"]=measure(ws,initial,base,palm,vector,True)
        except (ArithmeticError,ValueError,KeyError,IndexError,TypeError,RuntimeError,np.linalg.LinAlgError) as e:
            trial["issue"]=type(e).__name__
        if monotonic()<deadline:row["depth_estimate"]=trial
    return ranking
