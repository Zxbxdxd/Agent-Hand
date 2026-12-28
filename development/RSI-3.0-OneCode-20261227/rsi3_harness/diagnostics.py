"""Read-only multi-cause preview diagnostics and per-session accounting."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import time

from .outcome import classify_outcome
from .track_review import extract_features, summarize_tracking, compare_tracking

VERSION='rsi3-diagnostics/1'


def identity(value):
    raw=json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':'),ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def effective_plan(request,reply):
    """Return only the represented executable arguments, even for a rejected proposal."""
    if request.get('segments') is not None:
        segments=(request['segments'] if request.get('clearance_mode','direct')=='direct'
                  else reply.get('clear_segments'))
        return {'segments':segments} if isinstance(segments,list) and segments else None
    if reply.get('plan_id') and request.get('observation_id') and (
            reply.get('observation_id')==request.get('observation_id')):
        return {'plan_id':reply['plan_id']}
    return None


def _interval(entry):
    tick=entry.get('first_tick',entry.get('tick'))
    if type(tick) is not int or tick<1:
        return None,[]
    if entry.get('interval') is not None:
        return entry['interval'],[entry['interval']]
    if entry.get('segment')==1:
        return (None,[0,1]) if tick==1 else (tick,[tick])
    return tick-1,[tick-1]


def _failure(kind,reason,source,raw,adjust,missing,level):
    item=dict(kind=kind,reason=reason,source=source,raw=deepcopy(raw),
              adjust=list(adjust),missing=list(missing),level=level)
    if isinstance(raw,dict):
        for key in ('segment','side','link','box','lens','roi','obstacle','near_return_m',
                    'required_m','first_pair','sample'):
            if key in raw:
                item[key]=raw[key]
        if kind in ('visibility','sweep_hit'):
            item['display_tick']=raw.get('first_tick',raw.get('tick'))
            interval,possible=_interval(raw)
            item.update(raw_interval=interval,possible_intervals=possible)
            if interval is None:
                item['missing'].append('original_interval')
    return item


def explain_preview(request,reply,observation):
    a=reply.get('assessment') or {}
    env=a.get('environment') or {}
    view=env.get('visibility') or {}
    signals=[]
    for i,reason in enumerate(a.get('issues') or []):
        signals.append(_failure('issue',reason,'assessment.issues[%d]'%i,reason,(),(),
                                'insufficient' if reason=='view_coverage_insufficient' else 'rejection'))
    for i,gap in enumerate(view.get('gaps') or []):
        item=_failure('visibility',gap.get('reason'),'assessment.environment.visibility.gaps[%d]'%i,
                      gap,('observation_pose','measured_opening','approach_direction'),
                      ('occluder_identity','ray') if gap.get('reason')!='outside_fov' else (),
                      'insufficient' if view.get('required') is not False else 'advisory')
        item['occluder_identity']=None
        signals.append(item)
    for i,hit in enumerate(env.get('hits') or []):
        src='assessment.environment.hits[%d]'%i
        item=_failure('sweep_hit',hit.get('obstacle'),src,hit,
                      ('entry_axis','open_pose','closing_sequence','candidate'),
                      ('contact_part','physical_contact') if hit.get('obstacle')!='depth' else ('depth_identity',),
                      'rejection')
        item['contact_part']=None
        signals.append(item)
    for i,arm in enumerate(a.get('arm_issues') or []):
        signals.append(_failure('arm',arm.get('reason'),'assessment.arm_issues[%d]'%i,arm,
                                ('shoulder','wrist_orientation','entry_axis'),(),'rejection'))
    sep=a.get('wrist_separation') or {}
    if sep or 'body_clearance' in (a.get('issues') or []):
        signals.append(_failure('body','body_clearance' if 'body_clearance' in (a.get('issues') or [])
                                else 'reviewed_initial_separation','assessment.wrist_separation',
                                sep or {'minimum_mm':a.get('robot_gap_under_5mm')},
                                ('approach_direction','other_arm','pelvis_reference'),
                                () if 'first_pair' in sep else ('first_pair',),
                                'advisory' if sep.get('applied') else 'rejection'))
    for i,row in enumerate(env.get('inspection') or []):
        signals.append(_failure('geometry_detail',row.get('stage'),'assessment.environment.inspection[%d]'%i,
                                row,(),row.get('missing',()),'detail'))
    guide=reply.get('entry_guidance') or {}
    if guide.get('status')=='budget_exhausted':
        signals.append(_failure('solver','budget_exhausted','entry_guidance',guide,('candidate_order',),
                                ('untried_paths',),'budget'))
    blocked=reply.get('obstruction') or (reply.get('tracking') or {}).get('obstruction')
    if blocked or reply.get('execution_status')=='obstructed':
        blocked=blocked or {}
        signals.append(_failure('tracking',blocked.get('reason','obstructed'),'tracking.obstruction',blocked,
                                ('split_translation_and_turn','other_arm','entry_axis'),(),'obstructed'))
    plan=effective_plan(request,reply)
    vision=(observation or {}).get('vision') or {}
    frame=env.get('frame_id') or reply.get('observation_id') or vision.get('frame_id')
    current=bool(frame and frame==vision.get('frame_id') and vision.get('stale') is False
                 and not env.get('stale') and (not env or env.get('checked') is True))
    candidates=list(dict.fromkeys(spec['candidate'] for seg in request.get('segments',[])
                         for side in ('left','right') for spec in [seg.get(side) or {}] if spec.get('candidate')))
    starts=[s for s in signals if s['kind']=='visibility' and s.get('display_tick')==s.get('segment')==1]
    static=[]
    for item in env.get('inspection') or []:
        if not (item.get('stage')=='visibility' and item.get('segment')==1 and item.get('frame_id')==frame
                and item.get('motion_authorized') is False and view.get('required') is True
                and current and a.get('feasible') is False and 'view_coverage_insufficient' in a.get('issues',[])):
            continue
        for stage in item.get('intervals',[]):
            g=stage.get('first_gap') or {}
            raw=g.get('raw') or {}
            if stage.get('phase')=='measured_static' and any(
                    x.get('side')==item.get('side') and x.get('box')==raw.get('box') and
                    x.get('lens')==raw.get('lens') and x.get('reason')==raw.get('reason') for x in starts):
                static.append(dict(side=item.get('side'),part=g.get('part'),box=raw.get('box'),
                                   reason=raw.get('reason'),lens=raw.get('lens')))
    return dict(version=VERSION,motion_authorized=False,frame_id=frame,current=current,
                observation_id=request.get('observation_id'),issues=list(a.get('issues') or []),
                feasible=a.get('feasible'),candidate_ids=candidates,evidence=signals,static_constraints=static,
                entry_constraints=[{k:s.get(k) for k in ('side','box','reason','lens','possible_intervals')}
                                   for s in starts],
                mode=request.get('clearance_mode','direct' if 'segments' in request else 'plan_id'),
                request_sha256=identity(request),plan_sha256=identity(plan) if plan else None,
                requires_full_preview=True,distinct_causes=list(dict.fromkeys(
                    s['reason'] for s in signals if s['reason'] and s['kind']!='geometry_detail')),
                levels=sorted(set(s['level'] for s in signals)))


def compare_previews(rows):
    """A shared symptom is not an exact geometric cache hit or a shared refusal."""
    groups={}
    for row in rows:
        d=row.get('preview') or row
        for root in d['entry_constraints']:
            key=(row.get('session'),d['frame_id'],root['side'],root['box'],root['lens'],root['reason'])
            group=groups.setdefault(key,dict(frame_id=d['frame_id'],side=root['side'],box=root['box'],
                       lens=root['lens'],reason=root['reason'],requests=[],states=set(),candidates=set(),
                       variations=[],reusable_as_approval=False))
            group['requests'].append(d['request_sha256'])
            if row.get('state_sha256'):
                group['states'].add(row['state_sha256'])
            group['candidates'].update(d['candidate_ids'])
            group['variations'].append(dict(sequence=row.get('sequence'),issues=d['issues'],
                later_hits=[dict(segment=s.get('segment'),tick=s.get('display_tick'),obstacle=s.get('obstacle'))
                            for s in d['evidence'] if s['kind']=='sweep_hit']))
    result=[]
    for g in groups.values():
        g['distinct_requests']=len(set(g['requests']))
        g['distinct_states']=len(g.pop('states'))
        g['candidates']=sorted(g['candidates'])
        result.append(g)
    return result


class Journal:
    """One instance per task execution. Only consumes public data after the RPC."""
    def __init__(self,session,program,task,history=()):
        self.session=session
        self.program=program
        self.task=task
        self.state=0
        self.last=None
        self.tried={}
        self.starts=Counter()
        self.history=history
        self.sequence=0

    def record(self,tool,args,reply,before,after,*,context=None,duration_s=None):
        stamp=time.perf_counter()
        self.sequence+=1
        context=context or {}
        event=dict(skill=tool,args=args,output=reply,context=context)
        verdict=classify_outcome(event,after)
        observed=(before or {}).get('vision') or {}
        visible=(after or {}).get('vision') or {}
        key=(self.state,observed.get('frame_id'))
        if tool=='observe' or tool=='preview_bimanual':
            self.last=None
        row=dict(version=VERSION,session=self.session,program=self.program,task=self.task,
                 sequence=self.sequence,tool=tool,frame_id=visible.get('frame_id'),
                 before_frame_id=observed.get('frame_id'),state_version=self.state,
                 state_sha256=identity((before or {}).get('robot')),request_sha256=identity(args),
                 plan_sha256=None,disposition=verdict,motion_authorized=False,
                 wall_s=duration_s,elapsed_s=reply.get('elapsed_s'))
        if tool=='preview_bimanual':
            d=explain_preview(args,reply,after)
            row['preview']=d
            row['plan_sha256']=d['plan_sha256']
            batch=self.tried.setdefault(key,{})
            d['already_tried']=d['request_sha256'] in batch
            batch[d['request_sha256']]=self.sequence
            d['attempted_in_state']=len(batch)
            d['same_initial_symptom']=False
            for s in d['entry_constraints']:
                idx=(key,identity(s))
                d['same_initial_symptom']|=self.starts[idx]>0
                self.starts[idx]+=1
            features=extract_features(args,before,reply.get('assessment'))
            row['tracking_context']=[dict(feature=x,history=compare_tracking(x,self.history)) for x in features]
            if (verdict['disposition']=='computed' and d['feasible'] is True and d['current'] and
                    not d['issues'] and d['plan_sha256'] and d['frame_id']==key[1]):
                self.last=(key,d['plan_sha256'],self.sequence,deepcopy(reply['assessment']))
        elif tool=='move_bimanual':
            matched=bool(self.last and self.last[:2]==(key,identity(args)) and
                         self.last[2]+1==self.sequence and observed.get('stale') is False)
            row['matched_preview']=self.last[2] if matched else None
            row['plan_sha256']=identity(args)
            reference=dict(request=args,before=before,preview={'assessment':self.last[3]} if matched else None)
            row['tracking']=summarize_tracking(reference,after,event)
            self.last=None
        elif tool=='generate_grasps':
            entry=reply.get('entry_guidance') or {}
            row['generation']=dict(status=entry.get('status'),candidate_count=len(reply.get('candidates') or []),
                       solve_ms=reply.get('solve_ms'),entry_s=entry.get('elapsed_s'),order=entry.get('order',[]),
                       solver=entry.get('evaluations',[]),budget_exhausted=entry.get('budget_exhausted',
                                                                   entry.get('status')=='budget_exhausted'))
        elif tool=='observe':
            row['registration']=dict(reason=visible.get('reason'),status=visible.get('status'),
                                     registered=list(visible['registered']) if isinstance(visible.get('registered'),dict)
                                                else visible.get('registered'),
                                     stale=visible.get('stale'))
        if verdict['moved'] is not False or verdict['disposition'] in ('locked','reconcile'):
            self.last=None
            self.state+=1
        row['resulting_state_version']=self.state
        row['diagnostic_wall_s']=time.perf_counter()-stamp
        return row

    @staticmethod
    def public(row):
        out=dict(version=VERSION,frame_id=row['frame_id'],sequence=row['sequence'],motion_authorized=False,
                 state_version=row['resulting_state_version'],request_sha256=row['request_sha256'],
                 disposition=row['disposition']['disposition'],reason=row['disposition']['reason'],
                 missing=row['disposition']['missing'],invalidate=row['disposition']['invalidate'],
                 may_plan_new_cell=row['disposition']['may_plan_new_cell'])
        if 'preview' in row:
            d=row['preview']
            out.update(causes=d['distinct_causes'],levels=d['levels'],already_tried=d['already_tried'],
                       same_initial_symptom=d['same_initial_symptom'],entry_constraints=d['entry_constraints'],
                       static_constraints=d['static_constraints'],candidate_ids=d['candidate_ids'],
                       plan_sha256=d['plan_sha256'],tracking_evidence=[dict(
                           side=x['feature']['side'],segment=x['feature']['segment'],
                           matches=x['history']['matches'],obstructed=x['history']['obstructed'],
                           completed=x['history']['completed'],coverage=x['history']['coverage'])
                           for x in row['tracking_context']])
        if 'tracking' in row:
            t=row['tracking']
            out.update(tracking=t['status'],side=t['side'],tick=t['tick'],position_limit=t['position_limit'],
                       rotation_limit=t['rotation_limit'],matched_preview=row['matched_preview'],
                       entry_cell=row['disposition'].get('entry_cell'),
                       confirmed_ticks=row['disposition'].get('confirmed_ticks'),
                       completed_segments=row['disposition'].get('completed_segments'))
        return out
