"""Read-only disposition of public Toolkit receipts. Never retry an RPC or infer contact."""
from __future__ import annotations

import math

from .feedback import kinematic_ready

COMPUTE = frozenset(('generate_grasps','preview_bimanual','rigid_hand_path',
                     'palm_contact_pose','register_support_surface'))
MOTIONS = frozenset(('move_bimanual','change_stance','push_bimanual','release_bimanual',
                     'fine_translation'))
HARD = frozenset(('control_stop','attitude_protection','predicted_angle_protection',
                  'protection','protective_stop','timeout','disconnected','unknown',
                  'transport_lost','physical_state_unknown','execution_unknown',
                  'conflict','control_conflict','execution_conflict','conflicting_execution','lease_lost',
                  'protection_triggered','posture_protection','joint_protection','torque_protection',
                  'fault','physical_lock','stop_run','transport_timeout','connection_lost','stale_state',
                  'emergency_stop','stopped','locked'))
FLAGS = ('stop_run','physical_lock','physical_state_unknown','stopped_reason','stop_reason',
         'protection_triggered','execution_conflict','locked','error','fault','lease_lost',
         'emergency_stop','transport_lost','disconnected','stopped')
INVALIDATED = ('preview','approval','candidate','registered_objects','support','frame')


def _finite(v):
    return type(v) in (float,int) and math.isfinite(v)


def _vectors(value,size):
    return isinstance(value,(list,tuple)) and len(value)==size and all(_finite(v) for v in value)


def _pose(matrix):
    if not isinstance(matrix,(list,tuple)) or len(matrix)!=4 or not all(_vectors(v,4) for v in matrix):
        return False
    if any(abs(a-b)>1e-6 for a,b in zip(matrix[-1],(0,0,0,1))):
        return False
    x,y,z=(v[:3] for v in matrix[:3])
    return (all(abs(sum(v*v for v in row)-1.)<.002 for row in (x,y,z)) and
            abs(sum(a*b for a,b in zip(x,y)))<.002 and
            all(abs(x[(i+1)%3]*y[(i+2)%3]-x[(i+2)%3]*y[(i+1)%3]-z[i])<.002 for i in range(3)))


def _measured(robot):
    if not isinstance(robot,dict) or not _finite(robot.get('time_s')):
        return False
    if not (_vectors(robot.get('q_rad'),29) and _vectors(robot.get('dq_rad_s'),29) and
            _pose(robot.get('base_T')) and isinstance(robot.get('hands'),dict)):
        return False
    for side in ('left','right'):
        h=robot['hands'].get(side)
        if (not isinstance(h,dict) or not _pose(h.get('fk')) or not _pose(h.get('wrist_fk'))
                or not _vectors(h.get('encoder_rad'),6) or not _vectors(h.get('command_rad'),6)):
            return False
    return True


def _flags(*rows):
    result=[]
    for row in rows:
        if not isinstance(row,dict):
            result.append('malformed_signal')
            continue
        result.extend(str(row[k]) if isinstance(row.get(k),str) else k for k in FLAGS if row.get(k))
        for k in ('status','code','reason','execution_status','control_status'):
            token=row.get(k)
            if isinstance(token,str) and token in HARD:
                result.append(token)
    return list(dict.fromkeys(result))


def _budget(ctx):
    seconds=ctx.get('remaining_s')
    return (ctx.get('budget_current') is True and
            (seconds is None and ctx.get('no_video_limit') is True or _finite(seconds) and seconds>0)
            and type(ctx.get('remaining_calls')) is int and ctx['remaining_calls']>0)


def _obstruction_evidence(out,obs,ctx,req):
    """Require explicit final state, control/hold and carried-state attestations.
    Return a possible *new* cell boundary, never a pointer into a partially run action.
    """
    missing=[]
    trace=out.get('tracking') or {}
    stop=out.get('obstruction') or trace.get('obstruction') or {}
    prefix=out.get('completed_segments')
    ticks=(trace.get('feedback') or {}).get('control_ticks')
    planned=req.get('segments')
    if not (type(prefix) is int and isinstance(planned,list) and 0<=prefix<len(planned)
            and type(stop.get('segment')) is int and stop['segment']==prefix+1):
        missing.append('completed_segments')
    if not (type(ticks) is int and type(stop.get('tick')) is int and 0<stop['tick']<=ticks
            and type(ctx.get('confirmed_ticks')) is int and ticks==ctx['confirmed_ticks'] and ctx.get('reconciled') is True
            and ctx.get('dispatch_id') and out.get('dispatch_id')==ctx.get('dispatch_id')
            and ctx.get('matched_preview') is True and ctx.get('no_pending_dispatch') is True):
        missing.append('committed_prefix')
    side=stop.get('side')
    if (side not in ('left','right') or not all(_finite(stop.get(k)) and stop[k]>=0
                                              for k in ('remaining_mm','remaining_deg'))):
        missing.append('tracked_side_and_residual')
    robot=obs.get('robot') or {}
    if (not _measured(robot) or not kinematic_ready(robot) or not ctx.get('state_version')
            or obs.get('state_version')!=ctx.get('state_version')
            or out.get('observation',{}).get('state_version')!=ctx.get('state_version')
            or out.get('observation',{}).get('robot')!=robot
            or obs.get('time_s')!=robot.get('time_s') or ctx.get('synchronized') is not True
            or ctx.get('fresh') is not True):
        missing.append('fresh_stable_state')
    if (ctx.get('hold_confirmed') is not True or ctx.get('metatron_owner') is not True
            or ctx.get('protection_clear') is not True):
        missing.append('owner_hold_and_protection')
    if (ctx.get('contact_state')!='confirmed_empty' or ctx.get('contact_state_version')!=ctx.get('state_version')
            or any(item.get('held') or item.get('holding') for item in (out,ctx,obs,robot,req))
            or not isinstance(planned,list)
            or any(not isinstance(s,dict) or 'registration' in s or
                   any(not isinstance(s.get(k,{}),dict) or
                       set(s.get(k,{})) & {'candidate','contact_object_id','joints_rad','contact_local_m'}
                       for k in ('left','right')) for s in planned)):
        missing.append('empty_noncontact')
    if not _budget(ctx):
        missing.append('remaining_budget')
    if not (ctx.get('replan_supported') is True and isinstance(ctx.get('entry_cell'),str) and ctx['entry_cell'] and
            ctx.get('plan_invalidated') is True and ctx.get('previous_actions_replayable') is False):
        missing.append('full_cell_protocol')
    return missing


def classify_outcome(receipt,latest_observation):
    """The context is host evidence, never an action request or user-supplied override."""
    rr=receipt if isinstance(receipt,dict) else {}
    tool=rr.get('skill',rr.get('tool'))
    req=rr.get('args',{})
    out=rr.get('output',rr.get('reply',rr))
    ctx=rr.get('context',{})
    obs=latest_observation
    result=dict(motion_authorized=False,automatic_recovery=False,repeat_action=False,
                disposition='reconcile',may_recompute=False,may_plan_new_cell=False,
                physical_dispatch='unknown',moved=None,missing=[],locks=[],invalidate=list(INVALIDATED))

    def finish(why,**values):
        return dict(result,reason=why,**values)

    if not all(isinstance(v,dict) for v in (req,out,ctx,obs)) or not isinstance(tool,str):
        return finish('malformed_receipt',disposition='locked')
    reported=out.get('observation',{})
    signals=[out,out.get('outcome',{}),obs,reported,ctx]
    for item in (obs,reported):
        if isinstance(item,dict):
            rob=item.get('robot',{})
            signals.append(rob)
            if isinstance(rob,dict) and isinstance(rob.get('hands'),dict):
                signals.extend(rob['hands'].values())
    if not isinstance(obs.get('vision') or {},dict):
        return finish('malformed_vision',disposition='locked')
    locks=_flags(*signals)
    if locks:
        return finish(locks[0],disposition='locked',locks=locks,
                      moved=out.get('physical_state_changed') if type(out.get('physical_state_changed')) is bool else None)
    tracking=out.get('tracking',{})
    if (not isinstance(tracking,dict) or not all(isinstance(v,dict) for v in
        (tracking.get('feedback',{}),tracking.get('obstruction') or {},out.get('obstruction') or {}))):
        return finish('malformed_tracking',disposition='locked')
    changed=out.get('physical_state_changed')
    if type(changed) is not bool or any(s.get('physical_state_changed',changed) is not changed for s in signals):
        return finish('inconsistent_physical_state')
    result['moved']=changed
    result['last_confirmed_s']=(obs.get('robot') or {}).get('time_s')
    result['completed_segments']=out.get('completed_segments')
    result['confirmed_ticks']=(tracking.get('feedback') or {}).get('control_ticks')
    result['remaining_s']=ctx.get('remaining_s')
    result['remaining_calls']=ctx.get('remaining_calls')
    result['remaining_demo_s']=ctx.get('remaining_demo_s')
    result['elapsed_service_s']=ctx.get('elapsed_service_s')
    result['prefix_evidence']=tracking.get('prefix_evidence')
    result['frame_id']=(obs.get('vision') or {}).get('frame_id')
    result['state_version']=obs.get('state_version')
    execution=out.get('execution_status')
    blocked=(execution=='obstructed' or tracking.get('stalled') is True or
             bool(out.get('obstruction') or tracking.get('obstruction')))
    if out.get('status') not in ('completed','declined') or out.get('completed') is not True:
        return finish('unconfirmed_completion')
    acknowledgement=out.get('outcome',{})
    if (acknowledgement.get('status',out['status'])!=out['status'] or
            acknowledgement.get('execution_status',execution)!=execution or
            acknowledgement.get('completed',True) is not True):
        return finish('conflicting_acknowledgement')
    none=all(s.get('dispatch','none')=='none' for s in signals)
    if out.get('status')=='declined' or out.get('declined'):
        if (out.get('status')!='declined' or out.get('declined') is not True or not out.get('reason')
                or changed or not none or blocked or any(s.get('action_completed') or
                    s.get('recoverable') is False or
                    s.get('execution_status') not in (None,'not_started','not_applicable') for s in signals)
                or tool not in COMPUTE and not any(s.get('dispatch')=='none' for s in signals)):
            return finish('ambiguous_decline')
        return finish('no_dispatch_decline',disposition='declined',physical_dispatch='none',
                      may_recompute=tool in COMPUTE and _budget(ctx) and bool(result['frame_id'])
                      and (obs.get('vision') or {}).get('stale') is False,invalidate=['preview','approval'])
    if tool in COMPUTE or tool=='observe':
        if changed or not none or blocked or execution not in (None,'not_started','not_applicable','completed'):
            return finish('contradictory_compute')
        preview=tool=='preview_bimanual'
        a=out.get('assessment') or {}
        if preview and (not isinstance(a,dict) or type(a.get('feasible')) is not bool):
            return finish('missing_assessment')
        failed=preview and not a['feasible'] or tool=='generate_grasps' and not out.get('found')
        valid=(obs.get('vision') or {}).get('stale') is False and bool(result['frame_id'])
        return finish('calculation_rejected' if failed else 'measurement_or_calculation',
                      disposition='rejected' if failed else 'observed' if tool=='observe' else 'computed',
                      physical_dispatch='none',invalidate=['preview','approval'] if failed else [],
                      may_recompute=bool(failed and valid and _budget(ctx)))
    if (tool in MOTIONS and not changed) or tool not in MOTIONS|{'hold'}:
        return finish('unconfirmed_motion_or_tool')
    if any(s.get('dispatch') in ('none','unknown','partial','pending') for s in signals):
        return finish('inconsistent_dispatch')
    if changed and out.get('physics_advanced') is not True:
        return finish('motion_not_confirmed')
    result.update(physical_dispatch='advanced' if changed else 'hold')
    if blocked:
        if tool!='move_bimanual' or not changed or execution!='obstructed' or tracking.get('stalled') is not True:
            return finish('inconsistent_obstruction')
        if (out.get('obstruction') and tracking.get('obstruction') and
                out['obstruction']!=tracking['obstruction']):
            return finish('conflicting_obstruction')
        missing=_obstruction_evidence(out,obs,ctx,req)
        return finish('obstructed',disposition='reconcile' if missing else 'new_cell_only',
                      missing=missing,may_plan_new_cell=not missing,
                      entry_cell=None if missing else ctx['entry_cell'],
                      must_reobserve=not missing,original_obstruction=out.get('obstruction') or tracking.get('obstruction'))
    if execution not in (None,'completed'):
        return finish('unknown_execution')
    return finish('tool_completed',disposition='completed',invalidate=list(INVALIDATED) if changed else [])
