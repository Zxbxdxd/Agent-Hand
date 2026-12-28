"""Offline single-segment empty-hand CAD diagnostic, based only on measured FK.
The supplied screen owns robot-only scratch space. No RPC, image or execution capability.
"""
from __future__ import annotations

from copy import deepcopy
from time import monotonic
import numpy as np

VERSION='arm-clearance-hint/1'
SIDES=('left','right')


def _finite_vector(v,n):
    return (isinstance(v,(list,tuple,np.ndarray)) and np.shape(v)==(n,) and
            all(type(x) is not bool and isinstance(x,(float,int,np.floating,np.integer)) and
                np.isfinite(x) for x in v))


def _validate(observation,segments,worktop):
    if not isinstance(observation,dict) or not isinstance(segments,list) or len(segments)!=1:
        return 'single_segment_required'
    robot=observation.get('robot')
    view=observation.get('vision') or {}
    if (not isinstance(robot,dict) or not isinstance(view,dict)
            or observation.get('time_s')!=robot.get('time_s') or
            not _finite_vector([robot.get('time_s')],1) or not _finite_vector(robot.get('q_rad'),29)
            or not _finite_vector(robot.get('dq_rad_s'),29)):
        return 'missing_or_unsynchronized_measurement'
    if worktop is not None and (not isinstance(worktop,dict) or not view.get('frame_id')
            or view.get('stale') is not False or view.get('calibration')!='current'
            or view['frame_id']!=worktop.get('frame_id') or worktop.get('observation_id')!=view['frame_id']
            or worktop.get('source')!='same_frame_top_and_front'):
        return 'expired_worktop'
    row=segments[0]
    if (not isinstance(row,dict) or set(row)-{'left','right','seconds','settle_s','label','pelvis_delta_m'}
            or not _finite_vector([row.get('seconds'),row.get('settle_s',0.)],2)
            or not .04<=row['seconds']<=15 or not 0.<=row.get('settle_s',0.)<=.6
            or not any(k in row for k in SIDES)):
        return 'not_a_free_reach'
    if 'pelvis_delta_m' in row and (not _finite_vector(row['pelvis_delta_m'],3)
                                  or np.max(np.abs(row['pelvis_delta_m']))>.17):
        return 'invalid_pelvis_offset'
    frames=[robot.get('base_T')]
    for side in SIDES:
        h=(robot.get('hands') or {}).get(side) or {}
        if not (_finite_vector(h.get('command_rad'),6) and _finite_vector(h.get('encoder_rad'),6)):
            return 'missing_hand_sample'
        if (np.max(np.abs(h['command_rad']))>.15 or
                np.max(np.abs(np.subtract(h['command_rad'],h['encoder_rad'])))>.085):
            return 'not_open_hand_evidence'
        frames.extend([h.get('fk'),h.get('wrist_fk')])
        if side not in row:
            continue
        ref=row[side]
        if (not isinstance(ref,dict) or ref.get('use_measured') is not True
                or ref.get('express','world') not in ('world','palm')
                or set(ref)-{'use_measured','delta_m','rotvec','express'}
                or any(not _finite_vector(ref.get(k,[0.,0.,0.]),3) for k in ('delta_m','rotvec'))):
            return 'unsupported_reference'
    for a in frames:
        q=np.asarray(a,dtype=float)
        if (q.shape!=(4,4) or not np.isfinite(q).all() or not np.allclose(q[3],[0,0,0,1])
                or not np.allclose(q[:3,:3].T@q[:3,:3],np.eye(3),atol=.002) or np.linalg.det(q[:3,:3])<.998):
            return 'invalid_fk'
    return None


def arm_clearance_hint(screen,observation,segments,*,worktop=None):
    """Never a clearance certificate. No hit still requires original full preflight."""
    t0=monotonic()
    out=dict(version=VERSION,status='unverified',scope='robot_cad_only',commands_dispatched=0,
             motion_authorized=False,full_preview_required=True,environment_verified=False,
             foot_force_feedback=False,estimated_first_pair=None,branches=[])
    def complete(**kv):
        return dict(out,elapsed_s=monotonic()-t0,**kv)
    try:
        reason=_validate(observation,segments,worktop)
        if reason:
            return complete(reason=reason)
        r=observation['robot']
        out.update(time_s=r['time_s'],frame_id=(observation.get('vision') or {}).get('frame_id'))
        screen.robot=deepcopy(r)
        screen.edge=deepcopy(worktop)
        # One snapshot and the exact same requested reference for both
        # evaluations. No averaging or other camera exposure.
        for setting in ('cad','measured'):
            parts,v=screen.assess(deepcopy(segments),mount=setting)
            nearest=v.get('first_pair')
            out['branches'].append(dict(mount=setting,closest_under_5mm=v.get('robot_gap_under_5mm'),
                    body_issue='body_clearance' in v['issues'],first_pair=nearest,
                    samples=len(parts[0][0]),peak_tilt_deg=v['max_tilt_deg'],
                    other_issues=[k for k in v['issues'] if k!='body_clearance']))
        reasons=[b['body_issue'] for b in out['branches']]
        out['branch_sensitive']=reasons[0]!=reasons[1]
        hits=[b['first_pair'] for b in out['branches'] if b['body_issue'] and b['first_pair'] is not None]
        if hits:
            out['estimated_first_pair']=min(hits,key=lambda h:(h['segment'],h['tick']))
        out['status']=('branch_sensitive' if out['branch_sensitive'] else
                       'predicted_conflict' if any(reasons) else 'no_conflict_predicted')
        return complete(reason=None)
    except (TypeError,ValueError,IndexError,RuntimeError,AttributeError,KeyError,np.linalg.LinAlgError) as exc:
        return complete(reason='invalid_or_unsolved_'+type(exc).__name__)
