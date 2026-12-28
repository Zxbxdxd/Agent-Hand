"""Separate IK, observed palm tracking, and task progress. No control or policy calls."""
from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

SIDES=('left','right')


def _array(v,shape):
    try:
        a=np.asarray(v,dtype=float)
        return a if a.shape==shape and np.isfinite(a).all() else None
    except (TypeError,ValueError,OverflowError):
        return None


def _pose(v):
    a=_array(v,(4,4))
    if (a is None or not np.allclose(a[3],[0,0,0,1],atol=1.e-6) or
            not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=.002)
            or np.linalg.det(a[:3,:3])<.998):
        return None
    return a


def extract_features(request,observation,assessment=None):
    """Compare like poses only. A relative request is not a measured motion."""
    features=[]
    robot=(observation or {}).get('robot') or {}
    base=_pose(robot.get('base_T'))
    hands=robot.get('hands') or {}
    for n,row in enumerate(request.get('segments',[]) or [],1):
        for i,side in enumerate(SIDES):
            spec=row.get(side)
            if not isinstance(spec,dict):
                continue
            # An old measurement is *not* the initial pose for segment n>1.
            this=(hands.get(side) or {}) if n==1 else {}
            that=(hands.get(SIDES[1-i]) or {}) if n==1 else {}
            start=_pose(this.get('wrist_fk'))
            other=_pose(that.get('fk'))
            arm=((assessment or {}).get('arm_fit') or {}).get(side,{})
            seconds=row.get('seconds')
            delta=_array(spec.get('delta_m',[0.,0.,0.]),(3,))
            rot=_array(spec.get('rotvec',[0.,0.,0.]),(3,))
            # Absolute poses, moving pivots and candidate endpoints cannot
            # be compared by the norm of an optional offset alone.
            relative=spec.get('use_measured') is True and not any(
                k in spec for k in ('candidate','xyz','xyzw','pivot_m','palm_offset_m'))
            info=dict(segment=n,side=side,seconds=seconds,measured_relative=relative,
                      paired=bool(row.get(SIDES[1-i])),nonoperating_side=SIDES[1-i],
                      rotation_deg=None if rot is None or not relative else float(np.rad2deg(np.linalg.norm(rot))),
                      translation_mm=None if delta is None or not relative else float(np.linalg.norm(delta)*1000),
                      wrist_reach_fraction=arm.get('wrist_reach_fraction'),
                      body_gap_under_5mm=(assessment or {}).get('robot_gap_under_5mm'),
                      start_wrist_base=None,other_palm_base=None,expression=spec.get('express','world'),
                      delta_base_m=None,rotation_base_rad=None)
            if base is not None:
                inv=np.linalg.inv(base)
                if relative and delta is not None and rot is not None:
                    wrist=_pose(this.get('fk'))
                    if info['expression']=='world' or (info['expression']=='palm' and wrist is not None):
                        axes=inv[:3,:3] if info['expression']=='world' else inv[:3,:3]@wrist[:3,:3]
                        info['delta_base_m']=(axes@delta).tolist()
                        info['rotation_base_rad']=(axes@rot).tolist()
                if start is not None:
                    info['start_wrist_base']=(inv@start).tolist()
                if other is not None:
                    info['other_palm_base']=(inv@other).tolist()
            features.append(info)
    return features


def compare_tracking(candidate,history):
    """Descriptive matching, within explicit local windows only. Never grants permission."""
    matches=[]
    limits={'translation_mm':15.,'rotation_deg':10.,'seconds':.35,'wrist_reach_fraction':.08}
    for item in history:
        x=item['feature']
        if (not x['measured_relative'] or not candidate['measured_relative']
                or any(x[k]!=candidate[k] for k in ('segment','side','expression','paired'))):
            continue
        if any(x[k] is None or candidate[k] is None or not abs(x[k]-candidate[k])<=d for k,d in limits.items()):
            continue
        if x.get('body_gap_under_5mm') is not None or candidate.get('body_gap_under_5mm') is not None:
            continue
        near=True
        for field,tol in (('delta_base_m',.02),('rotation_base_rad',math.radians(12.))):
            a,b=_array(candidate.get(field),(3,)),_array(x.get(field),(3,))
            if a is None or b is None or np.linalg.norm(a-b)>tol:
                near=False
                break
        if not near:
            continue
        for k in ('start_wrist_base','other_palm_base'):
            a,b=_pose(candidate[k]),_pose(x[k])
            if (a is None or b is None or np.linalg.norm(a[:3,3]-b[:3,3])>.06 or
                    Rotation.from_matrix(a[:3,:3]@b[:3,:3].T).magnitude()>math.radians(15)):
                near=False
                break
        if near and item.get('result') in ('obstructed','completed'):
            matches.append(item)
    failed=sum(r['result']=='obstructed' for r in matches)
    return dict(scope='similar_recorded_motion_only',matches=len(matches),obstructed=failed,
                completed=len(matches)-failed,
                coverage='unknown' if not matches else 'mixed' if 0<failed<len(matches)
                else 'obstruction_seen' if failed else 'completion_seen',
                sources=[m.get('source') for m in matches],reliability_estimate=None,
                motion_authorized=False)


def _terminal(goal,hand):
    actual=_pose(hand.get('fk'))
    p=_array(goal.get('xyz'),(3,))
    q=_array(goal.get('xyzw'),(4,))
    if actual is None or p is None or q is None or abs(np.linalg.norm(q)-1.)>.001:
        return None
    delta=(p-actual[:3,3])*1000
    turn=Rotation.from_matrix(Rotation.from_quat(q).as_matrix()@actual[:3,:3].T).as_rotvec()
    return dict(world_delta_mm=delta.tolist(),world_rotation_rad=turn.tolist(),
                mm=float(np.linalg.norm(delta)),deg=float(np.degrees(np.linalg.norm(turn))))


def consecutive(ticks):
    runs=[]
    for tick in sorted(set(ticks)):
        if runs and runs[-1][1]+1==tick:
            runs[-1][1]=tick
        else:
            runs.append([tick,tick])
    return runs


def summarize_tracking(reference,feedback,receipts):
    """Only the original preview may supply IK quality. Avoid inferring limiting axes."""
    preview=reference.get('preview') or {}
    a=preview.get('assessment') or {}
    out=receipts.get('output',receipts)
    track=out.get('tracking') or {}
    stop=out.get('obstruction') or track.get('obstruction') or {}
    base=stop.get('reference') or {}
    reason=stop.get('reason')
    obstructed=bool(stop or track.get('stalled') or out.get('execution_status')=='obstructed')
    geom=a.get('feasible')
    status=('geometry_ok_tracking_blocked' if geom is True else 'tracking_blocked') if obstructed else (
        'completed' if out.get('status')=='completed' and out.get('completed') is True and
        out.get('execution_status','completed')=='completed' else 'unconfirmed')
    pose=(feedback or {}).get('robot') or {}
    terminal={}
    for side in SIDES:
        hand=(pose.get('hands') or {}).get(side,{})
        goal=(out.get('goals') or {}).get(side,{})
        measured=_terminal(goal,hand) if isinstance(goal,dict) else None
        terminal[side]=dict(reported=deepcopy(track.get(side)),recomputed=measured,
                            goal=deepcopy(goal),fk=deepcopy(hand.get('fk')))
    samples=track.get('reference_samples') or []
    report=dict(motion_authorized=False,status=status,reason=reason,execution=out.get('execution_status'),
                completed=out.get('completed'),physical_state_changed=out.get('physical_state_changed'),
                task_progress=(feedback or {}).get('task',{}).get('success'),
                nominal={k:a.get(k) for k in ('feasible','wrist_mm','wrist_deg','max_tilt_deg',
                        'robot_gap_under_5mm','issues','arm_issues','arm_fit')},
                request_features=extract_features(reference.get('request') or {},reference.get('before') or {},a),
                terminal=terminal,readbacks=deepcopy(out.get('hand_readbacks')),
                actual=deepcopy(track.get('feedback')),obstruction=deepcopy(stop) or None,
                segment=stop.get('segment'),side=stop.get('side'),tick=stop.get('tick'),
                position_limit=base.get('position_limit'),rotation_limit=base.get('rotation_limit'),
                window_ticks=stop.get('window_ticks'),axis_evidence={},missing=[],
                actual_time_s=pose.get('time_s'))
    if not preview:
        report['missing'].append('matched_preview')
    if not track:
        report['missing'].append('tracking_readback')
    if not samples:
        report['missing'].extend(('individual_tick_limit_flags','axis_limit_samples'))
    else:
        expected=(track.get('feedback') or {}).get('control_ticks')
        if not isinstance(samples,list) or not all(isinstance(r,dict) for r in samples):
            report['missing'].append('malformed_reference_samples')
            return report
        for side in SIDES:
            rows=[r for r in samples if r.get('side')==side]
            if not rows:
                continue
            times=[r.get('control_tick') for r in rows]
            if any(type(t) is not int or t<1 for t in times) or times!=sorted(set(times)):
                report['missing'].append('invalid_order_'+side)
                continue
            by_flag={}
            for key in ('position_limit','rotation_limit','effort_limit_axes','joint_limit_axes'):
                if any(r.get(key) is None for r in rows):
                    report['missing'].append(key+'_'+side)
                    continue
                by_flag[key]=consecutive([r['control_tick'] for r in rows if r[key]])
            ack=set(times)
            missing=(consecutive(t for t in range(1,expected+1) if t not in ack)
                     if type(expected) is int and 0<expected<=40000 else None)
            poses=[]
            for r in rows:
                goal=_pose(r.get('world_T_goal'))
                fk=_pose(r.get('world_T_fk'))
                if goal is None or fk is None:
                    report['missing'].append('invalid_tick_fk_'+side)
                    continue
                delta=(goal[:3,3]-fk[:3,3])*1000.
                rot=Rotation.from_matrix(goal[:3,:3]@fk[:3,:3].T).as_rotvec()
                poses.append(dict(control_tick=r['control_tick'],segment=r.get('segment'),tick=r.get('tick'),
                    pre_fk_s=r.get('pre_fk_s'),post_fk_error_mm=delta.tolist(),post_fk_error_rad=rot.tolist(),
                    position_limit=r.get('position_limit'),rotation_limit=r.get('rotation_limit'),
                    joint_limit_axes=r.get('joint_limit_axes'),effort_limit_axes=r.get('effort_limit_axes')))
            report['axis_evidence'][side]=dict(intervals=by_flag,unverified_ticks=missing,recorded=len(rows),
                                               post_submit_residual=poses)
    return report


def align_history(history,receipt):
    """Offline verification of the original 20-column pre-submit FK history.
    The previous target in this log and the final post-submit reading differ by one tick.
    """
    out=receipt['output']
    stop=out['obstruction']
    reference=stop['reference']
    track=out['tracking']['feedback']
    side=stop['side']
    expected=track['control_ticks']
    a=np.asarray(history,dtype=float)
    if (a.ndim!=2 or a.shape[1]!=20 or not np.isfinite(a).all()
            or side not in SIDES or type(expected) is not int or expected<=0
            or track['source']!='pre_tick_encoder_fk' or stop['segment']!=1 or stop['tick']!=expected):
        raise ValueError('missing or unsupported tracking samples')
    dt=track['motion_s']/expected
    data=a[(a[:,1]==SIDES.index(side)) & (a[:,0]>=receipt['start_s']-1e-7) & (a[:,0]<receipt['end_s']-1.e-7)]
    if (len(data)!=expected or abs(dt-.02)>1.e-9 or not np.allclose(np.diff(data[:,0]),dt,rtol=0,atol=1e-8)
            or abs(data[-1,0]-reference['pre_fk_s'])>1.e-7
            or abs(data[-1,0]+dt-receipt['end_s'])>1.e-7
            or not np.allclose(data[-1,8:14],reference['bias'],atol=1e-9,rtol=0)):
        raise ValueError('feedback and observed stop do not align')
    bias=np.linalg.norm(data[:,8:11],axis=1)
    # A plateau at the final confirmed value is a measured equality.
    # Do not label earlier per-tick flags, torque or joint limits from it.
    same=np.flatnonzero(abs(bias-bias[-1])<=1e-10)+1
    rows=[]
    for i,r in enumerate(data):
        rows.append(dict(tick=i+1,side=side,segment=stop['segment'],pre_submit_s=float(r[0]),
                         prior_residual_mm=(r[2:5]*1000).tolist(),
                         prior_residual_rotation_rad=r[5:8].tolist(),
                         bias_world_m_rad=r[8:14].tolist(),position_bias_mm=float(bias[i]*1000),
                         rotation_bias_rad=float(np.linalg.norm(r[11:14])),
                         marker_world_m=r[14:17].tolist(),measured_palm_world_m=r[17:20].tolist(),
                         position_limit=reference['position_limit'] if i+1==expected else None,
                         rotation_limit=reference['rotation_limit'] if i+1==expected else None))
    return dict(intervals_at_final_position_bias=consecutive(same.tolist()),
                sample_count=len(rows),tick_period_s=dt,stall_window_ticks=stop['window_ticks'],
                post_submit_error=reference['current_error'],rows=rows,
                motion_authorized=False,first_saturated_tick=None,saturation_duration_s=None)
