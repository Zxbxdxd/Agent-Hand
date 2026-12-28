"""First-surface witnesses for measured self geometry, on a single optical grid.

Input is limited to installed visual CAD, measured shutter FK and one current
native depth exposure. No scene render, camera substitution or occupancy vote.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def unit_rays(K,shape):
    y,x=np.indices(shape,dtype=float)
    v=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(K).T
    if not np.allclose(v[...,2],1.,atol=1e-10):
        raise ValueError("non-standard optical basis")
    return v


def raster(portions,K,shape,near,*,max_pairs=4000000):
    """Closest z on integer rays. Input triangles must lie in front of near.
    Track outward normals and front-facing ambiguity separately from depth.
    Silhouette ties cannot establish identity across different shells.
    """
    height,width=shape
    expected=np.full(height*width,np.inf)
    index=np.full(height*width,-1,np.int32)
    normal=np.zeros((height*width,3))
    rays=unit_rays(K,shape).reshape(-1,3)
    pairs=0
    for number,points,faces in portions:
        points=np.asarray(points,float)
        if not np.isfinite(points).all() or np.min(points[:,2])<=near:
            raise ValueError("unresolved near crossing")
        uv=(points@K[:2,:].T)/points[:,2,None]
        if np.any(uv.min(0)>[width-1,height-1]) or np.any(uv.max(0)<0.):continue
        homogeneous=np.column_stack([uv,np.ones(len(uv))])
        limits=np.array([width-1,height-1])
        for a in range(0,len(faces),4096):
            part=faces[a:a+4096]
            p=homogeneous[part,:2]
            lo=np.maximum(0,np.ceil(p.min(1)-1.e-8).astype(np.int64))
            hi=np.minimum(limits,np.floor(p.max(1)+1.e-8).astype(np.int64))
            dim=np.maximum(hi-lo+1,0)
            size=np.prod(dim,axis=1)
            length=int(size.sum())
            if not length:continue
            pairs+=length
            if length>700000 or pairs>max_pairs:raise ValueError("optical query budget")
            active=np.flatnonzero(size)
            which=np.repeat(active,size[active])
            cursor=np.arange(length)-np.repeat(np.cumsum(size[active])-size[active],size[active])
            x=cursor%dim[which,0]+lo[which,0]
            y=cursor//dim[which,0]+lo[which,1]
            pixels=x+y*width
            tri=points[part[which]]
            orig=tri[:,0]
            e=tri[:,1]-orig
            f=tri[:,2]-orig
            n=np.cross(e,f)
            v=rays[pixels]
            dot=lambda a,b:np.einsum('ij,ij->i',a,b)
            den=dot(n,v)
            with np.errstate(divide="ignore",invalid="ignore"):
                cross=np.cross(v,orig)
                z=dot(n,orig)/den
                # v*t = orig + e*u + f*w. v x orig dotted with f = -u*den.
                u=-dot(cross,f)/den
                w=dot(cross,e)/den
            valid=(np.abs(den)>1.e-15)&(u>=-1e-9)&(w>=-1e-9)&(u+w<=1.+1.e-9)&(z>near)
            valid &= np.isfinite(z)&(z<expected[pixels])
            if not valid.any():continue
            indices=np.flatnonzero(valid)
            px=pixels[indices]
            np.minimum.at(expected,px,z[indices])
            first=indices[expected[px]==z[indices]]
            cells=pixels[first]
            axes=n[first]
            normal[cells]=axes/np.linalg.norm(axes,axis=1)[:,None]
            index[cells]=int(number)
    return expected.reshape(shape),index.reshape(shape),normal.reshape((*shape,3)),pairs


def installed(ws):
    """Only the exposure-frozen visual geometry of the two arms and palms."""
    m=ws.ik.m
    elements=[]
    for body,axes,origin,box,mesh in ws.exposure_shells.transforms:
        name=m.body(body).name
        if not name.startswith("robot_1/") or not any(token in name for token in ("revo2_","wrist","elbow")):
            continue
        start=int(m.mesh_vertadr[mesh])
        f=int(m.mesh_faceadr[mesh])
        world=m.mesh_vert[start:start+m.mesh_vertnum[mesh]]@axes.T+origin
        faces=m.mesh_face[f:f+m.mesh_facenum[mesh]]
        elements.append((name.split("/")[-1],world,faces))
    if not elements:
        raise ValueError("no measured robot shells")
    return elements


def predict(view,elements,adjustment):
    def transform():
        for ix,(_,xyz,faces) in enumerate(elements):
            sensor=(xyz-view.sensor[:3,3])@view.sensor[:3,:3]
            yield ix,(sensor-adjustment[:3,3])@adjustment[:3,:3],faces
    return raster(transform(),view.k,view.depth.shape,view.near)


def score(view,projection,protected):
    predicted,index,normal,_=projection
    matched=(index>=0)&(view.depth>view.near)&(view.depth<3.5)
    rays=unit_rays(view.k,view.depth.shape)
    delta=(view.depth-predicted)*np.linalg.norm(rays,axis=2)
    dot=np.einsum('ijk,ijk->ij',normal,rays)
    okay=matched&(abs(delta)<.003-1.e-9)&(dot<0.)&~protected
    error=abs(delta[matched&~protected])
    return okay,dict(comparable=len(error),within=int(okay.sum()),wrong_facing=int((matched&(dot>=0.)).sum()),
               median_mm=float(1000*np.quantile(error,.5)) if len(error) else None,
               p90_mm=float(1000*np.quantile(error,.9)) if len(error) else None)


def refine(view,elements,initial,eligible,tiles,limit=.003):
    """Diagnostic six-axis alignment on housing rays only. Exclude the test tiles."""
    pred,index,normal,_=initial
    z=view.depth
    ray=unit_rays(view.k,z.shape)
    housing=np.array([("wrist" in s or "hand_base" in s) for s,_,_ in elements])
    dot=(normal*ray).sum(2)
    valid=(index>=0)&eligible&housing[index]&(dot<-.35)&(z>view.near)&(np.abs(z-pred)*np.linalg.norm(ray,axis=2)<limit)
    train=valid&tiles
    test=valid&~tiles
    if min(train.sum(),test.sum())<96:raise ValueError("insufficient housing matches")
    xyz=z[valid,None]*ray[valid]
    axes=normal[valid]
    jac=np.column_stack((axes,np.cross(xyz,axes)))
    residual=(z[valid]-pred[valid])*dot[valid]
    keep=tiles[valid]
    delta=np.zeros(6)
    for _ in range(4):
        r=jac@delta+residual
        weights=np.sqrt(np.minimum(1.,.0004/np.maximum(abs(r[keep]),1.e-8)))
        delta,_,rank,s=np.linalg.lstsq(jac[keep]*weights[:,None],-residual[keep]*weights,rcond=None)
    if (rank!=6 or min(s)<1.e-5 or not np.isfinite(delta).all() or
            np.linalg.norm(delta[:3])>.004 or np.linalg.norm(delta[3:])>.018):
        raise ValueError("unqualified residual pose")
    update=np.eye(4)
    update[:3,:3]=Rotation.from_rotvec(delta[3:]).as_matrix()
    update[:3,3]=delta[:3]
    before=residual[~keep]
    after=(jac@delta+residual)[~keep]
    return update,dict(translation_mm=(delta[:3]*1000).tolist(),rotation_deg=np.degrees(delta[3:]).tolist(),
                 condition=float(s[0]/s[-1]),train=int(keep.sum()),test=int((~keep).sum()),
                 rms_before_mm=float(1000*np.sqrt(np.mean(before**2))),rms_after_mm=float(1000*np.sqrt(np.mean(after**2))))
