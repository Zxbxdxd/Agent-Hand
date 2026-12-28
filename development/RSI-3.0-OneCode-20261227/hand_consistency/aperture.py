"""A geometric lower-level diagnostic of the observed-free-space constraint.

Optimistically count the occlusions that would remain even if the entire
current opening were known. Never cut measured depth or produce authorizations.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from time import monotonic

from . import columns,shells,rays
from .sensors import bind
from .motion_space import merged


class BlockedVolume:
    """Project a moved set of boxes on the actual native grid (analysis only)."""
    def __init__(self,view,opening):
        from rsi_oven2.palm_geometry import _box_axes
        self.view=view
        pts=(opening-view.sensor[:3,3])@view.sensor[:3,:3]
        self.initial=pts
        self.anchors=columns.opening_grid(view,opening)
        h,w=view.depth.shape
        self.rays=shells.unit_rays(view.k,(h,w))
        self.shape=np.array([w,h])
        self.axes=_box_axes(pts)[0]
        self.center=pts.mean(axis=1)
        self.half=np.abs(np.einsum("nki,nij->nkj",pts-self.center[:,None,:],self.axes)).max(axis=1)
        self.calib=view.k
        self.stored=[]
        slots=max((len(merged(a)) for a in self.anchors.values()),default=0)
        self.holes=np.zeros((h*w,slots,2))
        for pixel,full in self.anchors.items():
            solids=merged(full)
            self.holes[pixel,:len(solids)]=solids
        self.holes=self.holes.reshape(h,w,slots,2)
        self.z=view.depth.astype(float)

    def penalty(self,change,attitude,origin):
        O=origin+change
        centers=(self.center-origin)@attitude.T+O
        axes=attitude@self.axes
        cubes=(self.initial-origin)@attitude.T+O
        if cubes[:,:,2].min()<=self.view.near:return 80000.,30000
        uv=cubes@self.calib.T
        uv=uv[:,:,:2]/uv[:,:,2,None]
        starts=np.floor(uv.min(axis=1)+.5).astype(int)
        ends=np.floor(uv.max(axis=1)+.5).astype(int)+1
        if np.any(starts<0) or np.any(ends>self.shape):return 60000.,20000
        f=0.
        n=0
        for (x0,y0),(x1,y1),link,c,o,size in zip(starts,ends,cubes,centers,axes,self.half):
            sl=np.s_[y0:y1,x0:x1]
            z=self.z[sl]
            mask=z<link[:,2].max()
            if not mask.any():continue
            m=self.rays[sl][mask]@o
            axis=c@o
            with np.errstate(divide="ignore",invalid="ignore"):
                u=(axis+size)/m
                v=(axis-size)/m
            near=np.maximum(np.minimum(u,v).max(axis=1),z[mask])
            far=np.maximum(u,v).min(axis=1)
            active=(far>near)
            if not active.any():continue
            low=near[active]
            high=far[active]
            covers=self.holes[sl][mask][active]
            empty=high-low
            for r in range(covers.shape[1]):
                empty-=np.maximum(0.,np.minimum(high,covers[:,r,1])-np.maximum(low,covers[:,r,0]))
            n+=np.count_nonzero(empty>1.e-9)
            f+=float(np.sum(np.maximum(empty,0.)))
        return f*1000.,int(n)


def run(root,allow,oven):
    from scipy.stats import qmc
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    p=screen.p
    ws=p.workspace
    v=ws.visibility
    held=exposure_objects(p.image.parent,ws,p.registrations)["cup"]["mask"]
    a,b=rays.shell_support(screen,d)
    ws.ik.poses(screen.body())
    opening=ws.sample(ws.ik.scratch)[ws.groups["right","hand"]]
    pos=np.array(d["observation"]["robot"]["hands"]["right"]["fk"])[:3,3]
    local=(pos-v.sensor[:3,3])@v.sensor[:3,:3]
    start=monotonic()
    space=BlockedVolume(v,opening)
    baseline=space.penalty(np.zeros(3),np.eye(3),local)
    def assess(x,distance):
        r=np.linalg.norm(x[:3])
        if r<=.0001:return [99999.,99999,99999.]
        vec=distance*x[:3]/r
        turn=distance*x[3:]
        length,n=space.penalty(vec,Rotation.from_rotvec(turn).as_matrix(),local)
        return [float(length+n*.045),n,length]
    sample=2*qmc.Sobol(6,seed=56).random_base2(8)-1.
    sample[:,2]=-.25-abs(sample[:,2])
    sample[:,3:]*=9
    sample[0]=np.r_[local/(-np.linalg.norm(local)),np.zeros(3)]
    candidates=sample.copy()
    profiles=[]
    seed=np.random.default_rng(203)
    for distance in (.002,.005,.01,.025,.04,.070):
        if monotonic()>start+130:break
        scores=[]
        for factor in (1.,.3,.1,.05):
            for x in candidates:
                if monotonic()>start+145:break
                current=x.copy()
                current[3:]=np.clip(current[3:],-10.,10.)
                scores.append((assess(current,distance),current))
            scores.sort(key=lambda pair:pair[0][0])
            candidates=np.repeat(np.asarray([i[1] for i in scores[:16]]),5,axis=0)
            candidates+=seed.normal(0,factor*np.array([.6,.6,.6,3.,3.,3.]),size=candidates.shape)
            if not scores or scores[0][0][1]==0:break
        if not scores:break
        candidate=scores[0][1]
        track=[]
        for alpha in (.25,.5,.75,1.):
            shift=distance*alpha*candidate[:3]/np.linalg.norm(candidate[:3])
            omega=distance*alpha*candidate[3:]
            boxes=space.initial-local
            updated=boxes@Rotation.from_rotvec(omega).as_matrix().T+local+shift
            world=updated@v.sensor[:3,:3].T+v.sensor[:3,3]
            data=columns.coverage(ws,"right",world,space.anchors,(a,b,held))
            track.append(dict(alpha=alpha,box_penalty=assess(candidate,distance*alpha),hull=data["totals"]))
        profiles.append(dict(distance=distance,tests=len(scores),best=scores[0][0],
                   optical_translation_unit=(candidate[:3]/np.linalg.norm(candidate[:3])).tolist(),
                   optical_omega_per_m=candidate[3:].tolist(),path=track))
        candidates=np.vstack((sample,np.array([c[1] for c in scores[:20]])))
    return dict(frame=counts,at_rest=baseline,profiles=profiles,elapsed_s=monotonic()-start,scope="endpoints_not_authority",
        robot_output=False,motion_authorized=False,new_exposures=False,physics_steps=0)
