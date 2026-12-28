"""Contact intent, part-level timelines and independent CAD witnesses.
The original whole-trajectory verdict remains authoritative, including on disagreed cases.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull, QhullError

STAMP=('frame_id','observation_id','object_id','instance_id')


def _finite(a,shape):
    try:
        x=np.asarray(a,dtype=float)
        if x.shape==shape and np.isfinite(x).all():
            return x
    except (TypeError,ValueError,OverflowError):
        pass
    return None


def contact_intent(candidate,registration,role=None,required=None):
    """Build an immutable proposal from the verified B74 digit and pad declarations."""
    b=candidate['binding']
    if (not all(b.get(k) and b[k]==registration.get(k) for k in STAMP)
            or b.get('side')!=candidate['side'] or b.get('world_T_object')!=registration.get('world_T_object')
            or not all(b.get(k)==registration.get(k) for k in ('frame_time_s','depth_time_s'))
            or b.get('source')!='sam3_wapr_rgbd' or b.get('pose_source')!='current'
            or b.get('calibration')!='current'):
        raise ValueError('contact registration changed')
    region=candidate.get('object_region')
    expected={(x.get('digit'),x.get('surface')) for x in required or []}
    allowed=[]
    for x in candidate.get('contacts') or []:
        if not (x.get('expected') is True and x.get('side')==candidate['side']
                and x.get('region')==region and x.get('link')
                and isinstance(x.get('active_stages'),list) and x.get('surface') and x.get('digit')):
            continue
        entry={key:x.get(key) for key in ('link','digit','surface','region','normal_object',
                  'point_object_m','active_stages','tolerance_m','pad_alignment')}
        allowed.append(entry)
    if not expected.issubset({(v['digit'],v['surface']) for v in allowed}):
        raise ValueError('digit intent mismatch')
    return dict(**{k:b[k] for k in STAMP},candidate_id=candidate['id'],side=candidate['side'],
                role=role,region=region,allowed=allowed,forbidden=[],direction='toward_surface',
                object_mesh_sha256=b['identity']['mesh_sha256'],hand_profile=candidate['profile_sha256'],
                hand_model=candidate['model_sha256'])


@lru_cache(maxsize=8)
def _cad(raw,digest):
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('CAD bytes do not match candidate')
    v=[]
    f=[]
    for row in raw.decode('utf-8').splitlines():
        tokens=row.split()
        if tokens[:1]==['v']:
            v.append([float(x) for x in tokens[1:4]])
        elif tokens[:1]==['f']:
            ids=[int(x.split('/')[0]) for x in tokens[1:]]
            if any(z<=0 for z in ids):
                raise ValueError('unsupported CAD face')
            f.extend((ids[0]-1,i-1,j-1) for i,j in zip(ids[1:-1],ids[2:]))
    x=np.asarray(v,float)
    idx=np.asarray(f,int)
    if (x.ndim!=2 or x.shape[1]!=3 or len(idx)<1 or len(idx)>500000 or
            idx.max()>=len(x) or not np.isfinite(x).all()):
        raise ValueError('invalid candidate mesh')
    triangles=x[idx]
    try:
        planes=ConvexHull(x).equations
    except QhullError:
        planes=None
    triangles.setflags(write=False)
    if planes is not None:
        planes.setflags(write=False)
    return triangles,planes,digest


def cad_mesh(path,digest):
    return _cad(Path(path).read_bytes(),digest)


def _triangle_witness(box,triangles):
    """SAT between the exact oriented link box and object triangles at one sample."""
    axes=box[1:]-box[0]
    # Recover the three edge directions from a parallelepiped in any corner order.
    basis=[]
    for v in axes[np.argsort(np.linalg.norm(axes,axis=1))]:
        size=np.linalg.norm(v)
        if size>1.e-12 and all(abs(v@b)<1.e-7*size for b in basis):
            basis.append(v/size)
            if len(basis)==3:
                break
    if len(basis)!=3:
        return None
    b=np.stack(basis)
    center=box.mean(0)
    corners=(box-center)@b.T
    half=abs(corners).max(0)
    if not np.allclose(abs(corners),half,rtol=1.e-5,atol=1.e-8):
        return None
    lo,hi=box.min(0),box.max(0)
    indexes=np.flatnonzero(((triangles.min(1)<=hi+1e-10)&(triangles.max(1)>=lo-1e-10)).all(1))
    points=(triangles[indexes]-center)@b.T
    if not len(points):
        return []
    edges=np.roll(points,1,axis=1)-points
    directions=np.concatenate([np.broadcast_to(np.eye(3),(len(points),3,3)),
                     np.cross(edges[:,0],edges[:,1])[:,None],
                     np.cross(edges[:,:,None,:],np.eye(3)).reshape(len(points),9,3)],axis=1)
    lengths=np.linalg.norm(directions,axis=2)
    active=lengths>1e-14
    directions/=np.where(active,lengths,1.)[:,:,None]
    shadow=points@directions.transpose(0,2,1)
    bound=abs(directions)@half
    separated=(shadow.min(1)>bound+1e-10)|(shadow.max(1)<-bound-1e-10)
    return indexes[~(separated&active).any(axis=1)].tolist()


def _cad_detail(path,margin,index,mesh):
    if mesh is None:
        return dict(status='not_available',conclusive_clearance=False)
    tri,planes,digest=mesh
    # One fixed separating normal over both endpoints plus the original arc
    # allowance can *confirm separation from this mesh* on this one interval.
    # A triangle hit at an endpoint is still only a link-envelope witness.
    pair=path[index:index+2]
    lower=None
    if planes is not None:
        lower=float(((pair.reshape(-1,3)@planes[:,:3].T)+planes[:,3]).min(0).max()-margin[index])
    if lower is not None and lower>1.e-9:
        status='separated_from_mesh_in_this_interval'
        witness=[]
    else:
        witness=[]
        for i,box in enumerate(pair):
            matches=_triangle_witness(box,tri)
            if matches:
                witness.append(dict(sample=index+i,triangle=matches[0],triangles=len(matches)))
        status='box_touches_mesh_at_sample' if witness else 'unresolved_continuous_sweep'
    return dict(status=status,mesh_sha256=digest,interval=index,lower_bound_m=lower,
                samples=witness,conclusive_clearance=False)


def _cad_sequence(path,margin,mask,index,mesh):
    """Bound *all* broad-phase hits. Never extrapolate one separated interval."""
    detail=_cad_detail(path,margin,index,mesh)
    if mesh is None or mesh[1] is None:
        return detail
    planes=mesh[1]
    pts=path.reshape(-1,3)
    vertex_min=((pts@planes[:,:3].T)+planes[:,3]).reshape(len(path),8,len(planes)).min(1)
    lower=np.minimum(vertex_min[:-1],vertex_min[1:]).max(1)-margin
    unresolved=mask & (lower<=1e-9)
    detail['separated_intervals']=_ranges(mask & ~unresolved)
    detail['unresolved_intervals']=_ranges(unresolved)
    detail['first_mesh_uncertainty']=None
    if unresolved.any():
        i=int(np.flatnonzero(unresolved)[0])
        detail['first_mesh_uncertainty']=_cad_detail(path,margin,i,mesh)
        detail['terminal_triangles']=(_triangle_witness(path[-1],mesh[0]) or [])[:4]
    return detail


def _ranges(mask):
    edges=np.diff(np.r_[False,mask,False].astype('i1'))
    return [[int(i),int(j-1)] for i,j in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))]


def _relation(intent,geom,part,trajectory,ranges,raw,terminal,sweep):
    if geom['object_id']!=intent.get('object_id'):
        return 'non_target_object'
    if not all(geom.get(k) and geom[k]==intent.get(k) for k in STAMP):
        return 'unbound_instance'
    if sweep['side']!=intent.get('side'):
        return 'wrong_hand'
    if len(ranges)>1 or ranges and ranges[-1][-1]!=len(trajectory)-2 and terminal and raw is not None:
        return 'exit_and_reentry' if len(ranges)>1 else 'contact_then_exit'
    if part in intent.get('forbidden',[]):
        return 'forbidden_part'
    allowed=[v for v in intent.get('allowed',[]) if v.get('link')==part]
    if not allowed:
        return 'palm_shell' if ('hand_base' in part or 'palm' in part) else 'unintended_link'
    if not terminal:
        return 'early_contact'
    if raw is not None:
        return 'original_sweep_rejected'
    if not ranges or ranges[-1][-1]!=len(trajectory)-2:
        return 'separating_or_no_final_touch'
    if sweep.get('candidate_id')!=intent.get('candidate_id'):
        return 'candidate_changed'
    if sweep.get('hand_profile')!=intent.get('hand_profile') or not sweep.get('hand_profile'):
        return 'hand_profile_changed'
    bounds=_finite(geom.get('region_bounds'),(2,3))
    if bounds is None or np.any(bounds[0]>bounds[1]):
        return 'unverified_region'
    phases=[a for a in allowed if sweep.get('phase') in a.get('active_stages',()) and
            a.get('region')==intent.get('region')==geom.get('region') and
            a.get('surface')==sweep.get('surfaces',{}).get(part) and a.get('surface')]
    if not phases:
        return 'phase_region_or_surface_mismatch'
    for rule in phases:
        p=_finite(rule.get('point_object_m'),(3,))
        normal=_finite(rule.get('normal_object'),(3,))
        tol=rule.get('tolerance_m')
        if (p is None or normal is None or abs(np.linalg.norm(normal)-1.)>.01
                or type(tol) not in (int,float) or not 0<=tol<=.01
                or np.any(p<bounds[0]-tol) or np.any(p>bounds[1]+tol)):
            continue
        # A label on an entire digit does not establish contact at a pad.
        # Check that the specified patch intersects the specific endpoint
        # box. Keep the original sweep test and forbid a wrong-side entry.
        box=trajectory[-1]
        if (p<box.min(0)-tol).any() or (p>box.max(0)+tol).any():
            continue
        try:
            planes=ConvexHull(box).equations
        except QhullError:
            continue
        if np.max(planes[:,:3]@p+planes[:,3])>tol:
            continue
        if (rule.get('surface')=='pad' and
                (type(rule.get('pad_alignment')) not in (int,float) or not 0.<rule['pad_alignment']<=1.)):
            continue
        direction=(box.mean(0)-trajectory[ranges[0][0]].mean(0))@normal
        if intent.get('direction')=='toward_surface' and direction < -1e-8:
            return 'consistent_terminal_proposal'
    return 'unverified_patch_or_direction'


def inspect_contact(intent,geometry,sweep):
    """Object-frame boxes. The passed kernel is the exact deployed broad-phase implementation."""
    kernel=geometry['kernel']
    boxes=np.asarray(sweep['boxes'],float)
    pad=np.asarray(sweep['margin'],float)
    bounds=np.asarray(geometry['bounds'],float)
    names=sweep['names']
    if (boxes.ndim!=4 or boxes.shape[2:]!=(8,3) or len(boxes)<2 or len(names)!=boxes.shape[1]
            or pad.shape!=(len(boxes)-1,len(names)) or bounds.shape!=(2,3)
            or not np.isfinite(bounds).all() or (bounds[0]>=bounds[1]).any()
            or not np.isfinite(boxes).all() or not np.isfinite(pad).all() or (pad<0).any()):
        raise ValueError('incomplete object-frame sweep')
    if sweep.get('frame_id')!=geometry.get('frame_id') or not sweep.get('frame_id'):
        raise ValueError('contact frame mismatch')
    mesh=geometry.get('mesh')
    if mesh is not None and (not intent.get('object_mesh_sha256') or mesh[2]!=intent['object_mesh_sha256']):
        raise ValueError('mesh binding changed')
    terminal=sweep.get('terminal') is True
    origin=sweep.get('origin') is True
    lo,hi=kernel.sweep_bounds(boxes,pad)
    overlap=kernel.overlap(lo,hi,*bounds)
    original=kernel.first_hit(boxes,bounds,terminal=terminal,margin=pad)
    obstacles=[]
    first=None
    series=[]
    for j,name in enumerate(names):
        trajectory=boxes[:,j]
        distances=np.maximum(trajectory.min(1)-bounds[1],bounds[0]-trajectory.max(1)).max(1)
        ranges=_ranges(overlap[:,j])
        touched=_ranges(distances<=0.)
        raw=kernel.first_hit(boxes[:,j:j+1],bounds,terminal=terminal,margin=pad[:,j:j+1]) if ranges else None
        index=None if raw is None else int(raw[0])
        if index is not None:
            obstacles.append((index,j))
        verdict='no_envelope_hit'
        detail=None
        when=ranges[0][0] if ranges else None
        if ranges:
            verdict=_relation(intent,geometry,name,trajectory,ranges,index,terminal,sweep)
            if len(touched)>1:
                verdict='exit_and_reentry'
            if raw is None and distances[0]<=0. and distances[-1]>0. and len(touched)==1:
                verdict='original_separating_prefix'
            if verdict not in ('consistent_terminal_proposal','original_separating_prefix'):
                problem=(when,j)
                first=min(first,problem) if first is not None else problem
            detail=_cad_sequence(trajectory,pad[:,j],overlap[:,j],index if index is not None else when,mesh)
        series.append(dict(box=j,part=name,side=sweep['side'],phase=sweep.get('phase'),segment=sweep['segment'],
                 first_interval=when,display_tick=max(1,when+1-int(origin)) if when is not None else None,
                 overlap_intervals=ranges,sampled_overlap=touched,exit_samples=[b+1 for _,b in touched if b+1<len(boxes)],
                 reentry_samples=[a for a,_ in touched[1:]],terminal_overlap=bool(distances[-1]<=0.),
                 minimum_axis_gap_mm=float(distances.min()*1000),final_axis_gap_mm=float(distances[-1]*1000),
                 original_unexpected_interval=index,relation=verdict,mesh=detail))
    if original!=min(obstacles,default=None):
        raise ValueError('per-part and original sweep disagree')

    def event(hit):
        if hit is None:
            return None
        i,j=hit
        return dict(segment=sweep['segment'],interval=i,display_tick=max(1,i+1-int(origin)),
                    side=sweep['side'],part=names[j],box=j,object_id=geometry['object_id'])

    return dict(version='rsi3-diagnostics/1',stage='contact',motion_authorized=False,
                physical_contact=None,frame_id=geometry['frame_id'],object_id=geometry['object_id'],
                candidate_id=sweep.get('candidate_id'),geometry_version=sweep.get('geometry_version'),
                segment=sweep['segment'],side=sweep['side'],phase=sweep.get('phase'),terminal=terminal,
                original_first_hit=event(original),first_unexpected=event(first),parts=series)
