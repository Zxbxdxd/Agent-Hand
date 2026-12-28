"""Budgeted, read-only ranking. Never calls a Toolkit, planner RPC, actuator or sensor."""
from __future__ import annotations

import hashlib
import json
import math
import time

VERSION='registered_entry/2'
FIELDS=('frame_id','observation_id','object_id','instance_id','frame_time_s','depth_time_s',
        'source','calibration','pose_source')


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def current(scene):
    r=scene.get('registration') or {}
    return (scene.get('stale') is False and bool(scene.get('frame_id')) and
            scene['frame_id']==r.get('frame_id')==r.get('observation_id') and
            r.get('source')=='sam3_wapr_rgbd' and r.get('calibration')=='current' and
            r.get('pose_source')=='current' and r.get('object_id') and r.get('instance_id') and
            type(r.get('frame_time_s')) in (int,float) and math.isfinite(r['frame_time_s']) and
            r['frame_time_s']==r.get('depth_time_s') and
            r.get('object_id') not in (scene.get('invalidated') or {}))


def disqualify(c,scene,constraints):
    r=scene['registration']
    fit=c.get('arm_fit') or {}
    fraction=fit.get('wrist_reach_fraction')
    if not c.get('id') or c.get('side')!=constraints.get('side'):
        return 'wrong_side_or_id'
    if any((c.get('registration') or {}).get(k)!=r[k] for k in FIELDS):
        return 'unbound_registration'
    if c.get('feasible') is not True or c.get('issues')!=[] or fit.get('flags')!=[]:
        return 'candidate_rejected'
    if type(fraction) not in (float,int) or not 0.<fraction<=1.:
        return 'wrist_reach'
    if not c.get('pre_count') or not c.get('contacts'):
        return 'missing_contact'
    if not set(constraints.get('digits',())).issubset(c['contacts']):
        return 'wrong_digits'
    return None


def _cost(c):
    fit=c['arm_fit']
    return (abs(fit['wrist_reach_fraction']-.8),abs(fit.get('straight_wrist_error_m',0.)),
            -float(c.get('rank',0.)),c['id'])


def rank_entries(candidates,scene,constraints,budget):
    """Cheap admissibility first. Divide the remaining time across distinct directions.
    evaluator is a local geometry function, never a robot API. A timeout means unknown.
    """
    clock=budget.get('clock',time.monotonic)
    begin=clock()
    deadline=budget['deadline']
    cap=budget['max_evaluations']
    if (type(cap) is not int or cap<0 or type(deadline) not in (int,float) or not math.isfinite(deadline)
            or type(budget.get('max_recommendations')) is not int or budget['max_recommendations']<1):
        raise ValueError('invalid remaining budget')
    recommendations=budget['max_recommendations']
    result=dict(schema=VERSION,motion_authorized=False,full_preview_required=True,
                frame_id=scene.get('frame_id'),side=constraints.get('side'),candidates=len(candidates),
                order=[],evaluations=[],suggestions=[],budget_exhausted=False,full_previews=0,
                skipped=[],distinct_paths=0,local_hypotheses=0,not_evaluated=[])
    def done(status):
        return dict(result,status=status,elapsed_s=max(0.,clock()-begin))

    if (not current(scene) or constraints.get('side') not in ('right','left') or
            not scene.get('state_version') or not scene.get('geometry_version')):
        return done('unbound')
    if constraints.get('requires_support') and not scene.get('support_bound'):
        return done('unregistered_support')
    result.update({k:scene['registration'][k] for k in FIELDS})
    evaluator=constraints['evaluate']
    directions=constraints['directions']
    if not directions or not callable(evaluator) or any(not d.get('name') for d in directions):
        raise ValueError('missing geometry solver or approach directions')
    active=[]
    seen={}
    for c in candidates:
        why=disqualify(c,scene,constraints)
        cid=c.get('id')
        if why:
            result['skipped'].append(dict(candidate=cid,reason=why))
            continue
        sig=fingerprint(c)
        if cid in seen:
            if seen[cid]!=sig:
                return done('conflicting_candidate')
            result['skipped'].append(dict(candidate=cid,reason='duplicate_candidate'))
            continue
        seen[cid]=sig
        active.append(c)
    active.sort(key=_cost)
    result['order']=[c['id'] for c in active]
    if not active:
        return done('no_reachable_candidate')
    # Directions interleave the candidates. No first candidate can consume a
    # complete local optimization budget before its peers receive a screen.
    todo=[(c,d) for d in directions for c in active]
    paths=set()
    ranking=[]
    best={}
    for j,(c,variant) in enumerate(todo):
        now=clock()
        row=dict(candidate=c['id'],direction=variant['name'])
        if now>=deadline or len(result['evaluations'])>=cap:
            why='local_deadline' if now>=deadline else 'evaluation_limit'
            result['not_evaluated'].append(dict(row,reason=why))
            result['budget_exhausted']=True
            continue
        left=min(len(todo)-j,cap-len(result['evaluations']))
        from .fit_budget import until as apportion
        until=apportion(now,deadline,todo[j:j+left])
        row['slice_s']=until-now
        try:
            verdict=evaluator(c,variant,until)
        except TimeoutError:
            verdict=dict(status='budget_exhausted',reasons=['solver_slice_elapsed'])
        end=clock()
        if end>until:
            verdict=dict(status='budget_exhausted',reasons=['solver_slice_elapsed'])
        if verdict.get('status') not in ('screened_out','budget_exhausted','proposed','unverified'):
            raise ValueError('invalid screening result')
        proposal=verdict.get('proposal')
        detail={k:v for k,v in verdict.items() if k!='proposal'}
        row.update(detail,elapsed_s=max(0.,end-now))
        if row['status']=='budget_exhausted':
            result['budget_exhausted']=True
        if row.get('path_sha256') and row['status']!='proposed':
            paths.add(row['path_sha256'])
            if type(row.get('cost')) in (float,int) and math.isfinite(row['cost']):
                # A screen with fewer conflicts may receive a full preview
                # sooner. It is never issued as an executable reference.
                value=(1,float(row['cost']))
                best[c['id']]=min(value,best.get(c['id'],(2,math.inf)))
        # Even a promising geometry has not been checked by the original
        # full-body preflight and must never be labelled feasible here.
        if row['status']=='proposed':
            if (not isinstance(proposal,dict) or proposal.get('reference')!='candidate_pregrasp'
                    or proposal.get('candidate')!=c['id'] or not math.isfinite(float(row['cost']))):
                raise ValueError('unbound geometric proposal')
            token=fingerprint({k:proposal[k] for k in ('candidate','xyz','xyzw','joints_rad')})
            paths.add(token)
            row['path_sha256']=token
            if not any(x[1]==token for x in ranking):
                ranking.append((float(row['cost']),token,dict(proposal,path_sha256=token)))
                best[c['id']]=min((0,float(row['cost'])),best.get(c['id'],(2,math.inf)))
        result['evaluations'].append(row)
    result['local_hypotheses']=len(result['evaluations'])
    result['distinct_paths']=len(paths)
    result['order']=[c['id'] for c in sorted(active,key=lambda c:(best.get(c['id'],(2,math.inf)),_cost(c)))]
    # One reference per candidate before a second direction. Keep unrealized
    # alternatives in the accounting, not as hidden approved plans.
    ordered=[]
    ids=set()
    for _,_,path in sorted(ranking):
        if path['candidate'] not in ids and len(ordered)<recommendations:
            ordered.append(path)
            ids.add(path['candidate'])
    result['suggestions']=ordered
    if ordered:
        return done('proposal')
    return done('budget_exhausted' if result['budget_exhausted'] else 'screened_only')
