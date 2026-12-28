"""Table-front observation in a single registered exposure. No controller or action API."""
import math
import json

import numpy as np


def table_front(cloud, base_T, item, patch):
    """Locate an observed front edge from a supported top and its vertical face.

    A line along a mask, shelf opening, image boundary or hand is insufficient.
    Preserve the original cloud including all unclassified returns for collision tests.
    """
    if (not patch or not item or item.get('cad')!='cup' or
            item.get('pose_source')!='current' or item.get('calibration')!='current' or
            item.get('source')!='sam3_wapr_rgbd' or item.get('fit_score',0.)<.25 or
            not item.get('frame_id') or item['frame_id']!=item.get('observation_id') or
            item.get('frame_time_s') is None or item['frame_time_s']!=item.get('depth_time_s') or
            patch.get('id')!='visible_surface_'+item['frame_id'] or
            patch.get('method')!='visible_rgbd_band' or patch.get('points',0)<48 or
            not 0.<=patch.get('p90_m',1.)<=.005):
        return None
    b=np.asarray(base_T,dtype=float)
    cup=np.asarray(item.get('world_T_object'),dtype=float)
    bounds=np.asarray(item.get('profile',{}).get('bounds'),dtype=float)
    n=np.asarray(patch.get('normal_world'),dtype=float)
    root=np.asarray(patch.get('root_world_m'),dtype=float)
    obs=np.asarray(cloud,dtype=float)
    if (b.shape!=(4,4) or cup.shape!=(4,4) or bounds.shape!=(2,3) or
            n.shape!=(3,) or root.shape!=(3,) or obs.ndim!=2 or obs.shape[1]!=3 or
            not all(np.isfinite(a).all() for a in (b,cup,bounds,n,root,obs)) or
            not .999<np.linalg.norm(n)<1.001 or n[2]<.993 or cup[2,2]<.98 or
            abs((cup[:3,3]-root)@n+bounds[0,2])>.012 or
            abs(patch.get('offset_m',1.)-bounds[0,2])>.012 or
            np.linalg.norm(b[:2,0])<.95):
        return None
    forward=b[:2,0]/np.linalg.norm(b[:2,0])
    left=np.array([-forward[1],forward[0]])
    origin=cup[:2,3]
    rel=obs[:,:2]-origin
    x,y,z=rel@forward,rel@left,(obs-root)@n
    roi=(x>-.49)&(x<.32)&(abs(y)<.45)
    on_top=roi&(abs(z)<.006)
    lower=roi&(z<-.014)&(z>-.21)
    points=[]
    for k in range(-17,18):
        strip=abs(y-.025*k)<.0125
        support=np.flatnonzero(strip&on_top)
        wall=strip&lower
        if len(support)<7 or not wall.any():
            continue
        i=support[np.argmin(x[support])]
        if not -.45<x[i]<-.06:
            continue
        # Require measured depth both on top and on a descending face.
        # Reject missing pixels and isolated object silhouettes.
        if (x[support]>x[i]+.065).sum()<3:
            continue
        face=z[wall&(abs(x-x[i])<.018)]
        if len(face)<4 or np.ptp(face)<.04 or np.max(face)<-.061:
            continue
        points.append([x[i],y[i]])
    if len(points)<8:
        return None
    points=np.array(points)
    X,Y=points.T
    best=None
    for i in range(len(X)):
        for j in range(i+1,len(X)):
            if Y[j]-Y[i]<.16:
                continue
            slope=(X[j]-X[i])/(Y[j]-Y[i])
            if abs(slope)>.75:
                continue
            keep=abs(X-X[i]-slope*(Y-Y[i]))<.009
            score=(int(keep.sum()),float(np.ptp(Y[keep])))
            if best is None or score>best[0]:
                best=(score,keep)
    if best is None or best[0][0]<8 or best[0][1]<.20:
        return None
    ok=best[1]
    slope,intercept=np.linalg.lstsq(np.column_stack([Y[ok],np.ones(int(ok.sum()))]),X[ok],rcond=None)[0]
    fit_error=float(np.max(abs(X[ok]-intercept-slope*Y[ok])))
    if not -.45<intercept<-.07 or fit_error>.012 or abs(slope)>.75:
        return None
    axis=(forward-slope*left)/math.hypot(1.,slope)
    lateral=np.array([-axis[1],axis[0]])
    along=points[ok]@np.vstack((forward,left))@lateral
    lo,hi=float(np.min(along)),float(np.max(along))
    if not lo<=0.<=hi:
        return None
    distance=intercept/math.hypot(1.,slope)
    edge=origin+distance*axis+.5*(lo+hi)*lateral
    height=root[2]-(edge-root[:2])@n[:2]/n[2]
    dx=rel@axis-distance
    dy=rel@lateral
    observed=dx[on_top&(dy>=lo)&(dy<=hi)&(dx>.0)]
    if len(observed)<60 or np.max(observed)<-distance or (edge-b[:2,3])@axis<=.08:
        return None
    return dict(front=[float(edge[0]),float(edge[1]),float(height)],
                forward=[float(axis[0]),float(axis[1]),0.],depth_m=float(np.max(observed)),
                width_m=hi-lo,object_id=item['object_id'],observation_id=item['observation_id'],
                frame_id=item['frame_id'],source='same_frame_top_and_front',
                observed_top_points=len(observed),face_strips=int(ok.sum()),
                max_line_error_m=fit_error,cup_setback_m=float(-distance))


def dense_front(folder,base_T,item,patch):
    """Retry the same edge rule with every measured z-buffer winner, not a new exposure."""
    key=item['instance_id']
    cam=json.loads((folder/'camera.json').read_bytes())
    info=json.loads((folder/'estimates.json').read_bytes())
    if (cam['time_s']!=item['frame_time_s'] or item['depth_time_s']!=cam['time_s']
            or cam.get('depth_registration')!='left_to_rgb_zbuffer'
            or info['calibration']['source']!='current' or info['method']!='same_frame_only'):
        return None
    initial=np.asarray(info['landmarks'][key]['raw'])
    aligned=np.asarray(info['estimates'][key]['raw'])
    if (not np.array_equal(aligned,item['world_T_object']) or
            not np.array_equal(initial[:3,:3],aligned[:3,:3])):
        return None
    offset=aligned[:3,3]-initial[:3,3]
    with np.load(folder/'depth.npz',allow_pickle=False) as values:
        z=values['z']
    if z.shape!=(1920,1088):
        return None
    with np.load(folder/'masks.npz',allow_pickle=False) as masks:
        if key not in masks or any(masks[k].shape!=z.shape for k in masks.files):
            return None
        excluded=np.logical_or.reduce([masks[k].astype(bool) for k in masks.files])
    y,x=np.nonzero(np.isfinite(z)&(z>.045)&(z<3.5)&~excluded)
    lens=np.asarray(cam['world_T_camera'])
    rays=np.column_stack((x,y,np.ones(len(y))))@np.linalg.inv(cam['K']).T
    points=(rays*z[y,x,None])@lens[:3,:3].T+lens[:3,3]+offset
    return table_front(points,base_T,item,patch)


def observe_worktop(host,answer,object_id,observation_id):
    """Bind only the support explicitly requested through register_support_surface."""
    view=host.view
    latest=host.latest
    if (not view or not latest or latest.get('stale') is not False or
            latest.get('frame_id')!=view.get('id') or view.get('id')!=observation_id or
            latest.get('calibration')!='current' or object_id in (latest.get('invalidated') or {})):
        return None
    item=host.registrations.get(object_id)
    if not item or item.get('cad')!='cup':
        return None
    view['findings']['worktop']=None
    if (not answer.get('found') or answer.get('frame_id')!=observation_id or
            item.get('object_id')!=answer.get('object_id') or item.get('object_id')!=object_id or
            item.get('observation_id')!=observation_id):
        return None
    base=host.sense()['base_T']
    edge=table_front(getattr(host.sensor,'environment',None),base,item,answer.get('patch'))
    if edge is None and answer.get('found') and answer.get('patch') and getattr(host,'image',None):
        try:
            edge=dense_front(host.image.parent,base,item,answer['patch'])
        except (OSError,KeyError,ValueError,TypeError,np.linalg.LinAlgError):
            edge=None
        if edge is not None:
            edge.update(sampling='all_valid_same_exposure',additional_exposures=0)
    if edge is not None:
        view['findings']['worktop']=edge
    return edge
