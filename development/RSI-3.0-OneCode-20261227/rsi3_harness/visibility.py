"""Audit the original visibility test. No rendering, no changes to the measured mask."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np


def exposure_objects(folder,workspace,registered):
    """Transfer only uniquely reversible current-frame SAM labels to the native lens."""
    from rsi_vision.registered_depth import neighbourhood
    frame=workspace.frame
    folder=Path(folder)
    camera=json.loads((folder/'camera.json').read_bytes())
    if camera.get('depth_registration')!='left_to_rgb_zbuffer':
        return {}
    rows=[]
    with np.load(folder/'masks.npz',allow_pickle=False) as masks:
        for key,item in registered.items():
            if (item.get('source')!='sam3_wapr_rgbd' or item.get('calibration')!='current'
                    or item.get('frame_id')!=frame or item.get('observation_id')!=frame
                    or item.get('pose_source')!='current' or item.get('object_id')!=key or
                    item.get('depth_time_s')!=camera['time_s'] or item.get('frame_time_s')!=camera['time_s']):
                continue
            inst=item.get('instance_id')
            if inst in masks:
                rows.append((key,item,masks[inst].astype(bool)))
    if not rows:
        return {}
    with np.load(folder/'depth.npz',allow_pickle=False) as z:
        depth=z['z']
    samples=neighbourhood(camera,depth,(depth>.045)&(depth<3.5),*[r[2] for r in rows])
    result={}
    for (key,item,_),mask in zip(rows,samples[4:],strict=True):
        # No mask gets transferred to new, previously unregistered left-grid samples.
        mask &= samples[1] & (samples[0]==workspace.visibility.depth)
        result[key]=dict(mask=mask,instance_id=item['instance_id'],frame_id=frame,
                         pose=workspace._collision_pose(item),bounds=item['profile']['bounds'])
    return result


def _attribution(frame,xy,depth,own,point):
    if depth<=0 or point is None:
        return 'unknown',None,'no_depth_return'
    u,v=xy
    found=[]
    for name,item in frame.get('objects',{}).items():
        if item.get('frame_id')!=frame['frame_id']:
            continue
        pose=np.asarray(item['pose'])
        bounds=np.asarray(item['bounds'])
        mask=np.asarray(item['mask'])
        if pose.shape!=(4,4) or bounds.shape!=(2,3) or mask.shape!=frame['coverage'].depth.shape:
            continue
        local=(point-pose[:3,3])@pose[:3,:3]
        if mask[v,u] and np.all(local>=bounds[0]) and np.all(local<=bounds[1]):
            found.append(name)
    if own:
        if found:
            return 'unknown',None,'conflicting_labels'
        return 'matched_self',None,'original_exposure_shell_mask_and_equal_optical_z'
    if len(found)!=1:
        return 'unknown',None,'ambiguous_instance' if found else 'no_bound_instance'
    key=found[0]
    if not frame.get('target'):
        return 'registered_object',key,'same_frame_mask_and_bound'
    role='registered_target' if key==frame['target'] else 'other_object'
    return role,key,'same_frame_mask_and_bound'


def _envelope_candidates(point,measured):
    # Membership in a box alone is not a proof of identity, even for the other hand.
    if point is None:
        return []
    result=[]
    for side,boxes in measured.get('hands',{}).items():
        data=np.asarray(boxes,float)
        if data.ndim!=3 or data.shape[1:]!=(8,3):
            continue
        for i in np.flatnonzero(((data.min(1)<=point)&(data.max(1)>=point)).all(1)):
            result.append(dict(side=side,box=int(i)))
    return result


def _ray(frame,measured,boxes,pad,anchor,gap):
    """Repeat the native ray refinement only for the reported interval and link."""
    view=frame['coverage']
    i=gap['first_tick']-1
    j=gap.get('box')
    if 'roi' not in gap or gap.get('lens')!='depth' or j is None:
        return dict(pixel=None,identity='unknown',basis=gap['reason'],behind='unverified')
    x,y,u,v=gap['roi']
    sl=np.s_[y:v+1,x:u+1]
    patch=view.depth[sl]
    own=view.own[sl] & (patch==view.own_z[sl])
    pair=boxes[i:i+2,j]
    distance=(pair-view.sensor[:3,3])@view.sensor[:3,2]
    far=float(distance.max()+pad[i,j])
    unknown=patch<far
    if own.any():
        original=view._opening(anchor) if anchor is not None else None
        view._refine(unknown,patch,own,x,y,pair,pad[i,j],original)
    external=unknown & ~own
    active=external if external.any() else unknown
    if not active.any():
        return dict(pixel=None,identity='unknown',basis='ray_not_reproduced',behind='unverified')
    near=float(np.min(patch[active]))
    expected=gap.get('near_return_m') or 0.
    if abs(near-expected)>1.e-7:
        return dict(pixel=None,identity='unknown',basis='ray_disagreement',behind='unverified')
    mask=active & (patch==near)
    row,col=map(int,np.argwhere(mask)[0])
    xy=[x+col,y+row]
    direction=np.linalg.solve(view.k,np.array([*xy,1.],float))
    ray=view.sensor[:3,:3]@direction
    point=view.sensor[:3,3]+near*ray if near>0. else None
    matched=bool(own[row,col])
    identity,key,basis=_attribution(frame,xy,near,matched,point)
    original=frame.get('registered_native')
    query=frame.get('shell_query')
    shell=(query(frame['frame_id'],xy,view.sensor[:3,3],ray,near,view.near,far)
           if query is not None and near>0. else None)
    additions=None
    if original is not None and np.shape(original)==view.depth.shape:
        additions=int(np.count_nonzero(unknown & (patch>0) & ~np.asarray(original,bool)[sl]))
    return dict(pixel=xy,tied_nearest=int(mask.sum()),unverified_pixels=int(unknown.sum()),
                additional_native_only_pixels=additions,
                external_pixels=int(external.sum()),identity=identity,object_id=key,basis=basis,
                self_mask=matched,exposure_shell=shell,hand_envelope_candidates=_envelope_candidates(point,measured),
                ray_camera=direction.tolist(),origin_world_m=view.sensor[:3,3].tolist(),
                world_hit_m=point.tolist() if point is not None else None,
                near_return_m=near or None,required_m=far,behind='unverified')


def inspect_visibility(frame,measured,sweep):
    """Separate a still opening, encoder/command transition and subsequent sweep.

    'origin' is true only on the first segment when the original planner prepends
    the measured opening. The raw start interval is zero-based in each segment.
    """
    side=sweep['side']
    fid=frame.get('frame_id')
    out=dict(version='rsi3-diagnostics/1',stage='visibility',motion_authorized=False,
             side=side,link=sweep.get('link','hand'),segment=sweep.get('segment'),frame_id=fid,
             intervals=[],missing=[])
    view=frame.get('coverage')
    if (not fid or view is None or frame.get('stale') is not False or
            frame.get('calibration')!='current' or fid!=measured.get('frame_id') or
            fid!=sweep.get('frame_id') or side not in ('left','right') or
            measured.get('state_version') is None or measured['state_version']!=sweep.get('state_version')):
        return dict(out,status='unverified',missing=['same_frame_and_state'])
    boxes=np.asarray(sweep['boxes'],float)
    pad=np.asarray(sweep['margin'],float)
    names=sweep.get('names',())
    if (boxes.ndim!=4 or boxes.shape[2:]!=(8,3) or len(boxes)<2 or
            pad.shape!=(len(boxes)-1,boxes.shape[1]) or boxes.shape[1]==0 or
            not np.isfinite(boxes).all() or not np.isfinite(pad).all() or np.any(pad<0)):
        return dict(out,status='unverified',missing=['finite_sweep'])
    origin=sweep.get('origin') is True
    start=np.asarray(measured.get('hands',{}).get(side,[]),float)
    if origin and (sweep.get('segment')!=1 or not np.array_equal(boxes[0],start)):
        return dict(out,status='unverified',missing=['measured_opening'])
    link=out['link']
    anchor=start if origin else None

    def interval(kind,points,margin,offset,raw=None):
        gap=deepcopy(raw) if raw is not None else view.gap(points,margin,measured=anchor)
        result=dict(phase=kind,checked_intervals=len(points)-1 if gap is None else None,
                    extent=len(points)-1,first_gap=None)
        if gap:
            i=gap['first_tick']-1+offset
            box=gap.get('box')
            end=gap['last_tick']-1+offset
            result['first_gap']=dict(raw=gap,side=side,segment=out['segment'],link=link,
                         box=box,part=names[box] if type(box) is int and 0<=box<len(names) else None,
                         raw_interval=i if kind!='measured_static' else None,
                         raw_last_interval=end if kind!='measured_static' else None,
                         display_tick=max(1,i+1-int(origin)) if kind!='measured_static' else None,
                         ray=_ray(frame,measured,points,margin,anchor,gap))
        return result

    if origin:
        stationary=np.stack((start,start))
        out['intervals'].append(interval('measured_static',stationary,np.zeros_like(pad[:1]),0))
        out['intervals'].append(interval('encoder_to_plan',boxes[:2],pad[:1],0))
    skip=int(origin)
    if len(boxes)>skip+1:
        out['intervals'].append(interval('planned_sweep',boxes[skip:],pad[skip:],skip))
    else:
        out['missing'].append('planned_sweep')
    # Retain original ordering, including a projection refusal anywhere along
    # the segment taking precedence over depth gaps. Never sort it by tick.
    if sweep.get('original_gap'):
        out['original']=interval('original',boxes,pad,0,sweep['original_gap'])['first_gap']
    out['status']='unverified' if out['missing'] or any(
        row['first_gap'] for row in out['intervals']) else 'no_gap_in_checked_intervals'
    out['opening_sha256']=hashlib.sha256(boxes[0].astype('<f8').tobytes()).hexdigest()
    return out
