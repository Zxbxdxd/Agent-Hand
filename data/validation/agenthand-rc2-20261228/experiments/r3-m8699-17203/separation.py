"""CAD-only review of pre-existing close wrist/hip pairs during empty withdrawal.

The underlying distance queries and all non-CAD checks stay unchanged.
The result cannot by itself authorize any action or any contact.
"""
import math
import numpy as np

SIDES=('left','right')
MIN_GAP=.0005
NUMERIC_EPS=1.e-7
EXIT=.002


def samples(hulls,q):
    # These are the very same two body-only distance queries used by
    # the original IK path check. Unknown or non-finite values are fatal.
    pairs={}
    for hull in hulls:
        for pair,gap in hull.gaps(q).items():
            if not math.isfinite(gap):
                raise ValueError('nonfinite robot gap')
            key=tuple(sorted(pair))
            pairs[key]=min(float(gap),pairs.get(key,math.inf))
    return pairs


def same_side_pair(names):
    for side in SIDES:
        wrist={side+'_wrist_'+axis+'_link' for axis in ('yaw','pitch','roll')}
        hip={side+'_hip_'+axis+'_link' for axis in ('yaw','pitch','roll')}
        if len(set(names)&wrist)==1 and len(set(names)&hip)==1:
            return side
    return None


def pair_names(model,pair):
    return [model.body(int(model.geom_bodyid[i])).name.split('/')[-1] for i in pair]


def close_review(model,measured,history,rows,snapshot,parts):
    """Permit just an initially close, continuously separating prefix.

    Missing pairs in a complete per-tick trace are outside the 5 mm broad
    phase. No estimates from another view or a future task enter this test.
    """
    result=dict(policy='empty_wrist_separation/1',applied=False,threshold_mm=MIN_GAP*1000,
                motion_authorized=False,initial=[],reason='outside_scope')
    if not history or not all(isinstance(row,dict) for row in history):
        return result
    initial={key for key,value in history[0].items() if value<MIN_GAP}
    result['initial']=[dict(names=pair_names(model,k),gap_mm=history[0][k]*1000,
                           measured_mm=measured[k]*1000 if k in measured else None)
                       for k in sorted(initial)]
    if not initial:
        return dict(result,reason='new_close_pair')
    if len(rows)!=1 or len(parts)!=1 or len(history)<4:
        return result
    row=rows[0]
    if set(row)-{'seconds','label','settle_s','left','right'}:
        return result
    for side in SIDES:
        spec=row.get(side)
        if (not spec or spec.get('use_measured') is not True or
                set(spec)-{'delta_m','use_measured','express','rotvec'}):
            return result
        h=snapshot['hands'][side]
        cmd=np.asarray(h['command_rad'])
        enc=np.asarray(h['encoder_rad'])
        if (cmd.shape!=(6,) or enc.shape!=(6,) or not np.isfinite(cmd-enc).all()
                or np.max(abs(cmd))>.15 or np.max(abs(cmd-enc))>.085):
            return dict(result,reason='not_empty')
    all_below={k for row in history for k,value in row.items() if value<MIN_GAP}
    if initial!=all_below or initial!={k for k,g in measured.items() if g<MIN_GAP}:
        return dict(result,reason='new_or_unbound_pair')
    palms=parts[0][5]
    if len(palms)!=len(history):
        return dict(result,reason='timing_mismatch')
    base=np.asarray(snapshot['base_T'])
    if base.shape!=(4,4) or not np.isfinite(base).all():
        return dict(result,reason='unbound_frame')
    exits=[]
    for key in sorted(initial):
        side=same_side_pair(pair_names(model,key))
        if side is None:
            return dict(result,reason='not_ipsilateral_wrist_hip')
        sign=1. if side=='left' else -1.
        out=sign*base[:3,1]
        start=np.asarray(snapshot['hands'][side]['fk'])
        if (start.shape!=(4,4) or not np.isfinite(start).all() or not start[:3,0]@out<-.65 or
                not all(np.asarray(x[side])[:3,0]@out<-.65 for x in palms)):
            return dict(result,reason='palm_not_inward')
        gaps=[measured[key]]+[sample.get(key,.005) for sample in history]
        if any(not math.isfinite(x) or x < -NUMERIC_EPS for x in gaps):
            return dict(result,reason='penetration_or_invalid_gap')
        opening=next((i for i,g in enumerate(gaps) if g>=MIN_GAP),None)
        if opening is None or opening>min(32,len(gaps)//2):
            return dict(result,reason='not_separating_in_time')
        if any(b+NUMERIC_EPS<a for a,b in zip(gaps[:opening],gaps[1:opening+1])):
            return dict(result,reason='initial_gap_decreased')
        if min(gaps[opening:])<MIN_GAP or gaps[-1]<EXIT:
            return dict(result,reason='insufficient_exit_or_reentry')
        path=np.asarray([(np.asarray(t[side])[:3,3]-start[:3,3])@out for t in palms])
        if (not np.isfinite(path).all() or path[-1]<.015 or np.min(path[:opening])<-.0001
                or path[opening-1]<.0001):
            return dict(result,reason='no_outward_clearance')
        exits.append(dict(side=side,clear_sample=opening-1,terminal_gap_mm=1000*gaps[-1],
                          lateral_travel_mm=1000*float(path[-1])))
    return dict(result,reason='verified_separating_prefix',applied=True,exits=exits)


def inspect_free_start(inspect,model,hulls,q,rows,snapshot,parts):
    """Evaluate the active clearance interval and retain the unadjusted reading."""
    traces=[segment[-1].pop('_body_clearance_samples',[]) for segment in parts]
    notes=[part[-1] for part in parts]
    assessment=inspect(notes)
    if 'body_clearance' not in assessment['issues']:
        return assessment
    raw=samples(hulls,q)
    result=close_review(model,raw,traces[0] if len(traces)==1 else [],rows,snapshot,parts)
    result['original_issues']=list(assessment['issues'])
    result['original_minimum_mm']=assessment['robot_gap_under_5mm']
    for segment,sequence in enumerate(traces,1):
        for t,sample in enumerate(sequence):
            close=[(v,k) for k,v in sample.items() if v<MIN_GAP]
            if close:
                gap,pair=min(close)
                result['first_pair']=dict(names=pair_names(model,pair),segment=segment,
                                          sample=t,gap_mm=1000.*gap)
                break
        if 'first_pair' in result:
            break
    if result['applied']:
        # Recompute the minimum only after each pair has left its initial
        # near-contact interval. Keep every other sample, including moves
        # unrelated to the withdrawing wrist. No feasibility flag is set.
        cutoffs={k:x['clear_sample'] for k,x in zip(
            sorted(k for k,g in traces[0][0].items() if g<MIN_GAP),result['exits'])}
        clearance=min((g for i,values in enumerate(traces[0]) for k,g in values.items()
                       if i>=cutoffs.get(k,0)),default=None)
        result['remaining_minimum_mm']=None if clearance is None else 1000.*clearance
        revised=inspect([dict(notes[0],robot_gap_under_5mm=result['remaining_minimum_mm'])])
        if not set(assessment['issues'])-{'body_clearance'}<=set(revised['issues']):
            raise ValueError('unrelated clearance check changed')
        assessment=revised
    assessment['wrist_separation']=result
    return assessment
