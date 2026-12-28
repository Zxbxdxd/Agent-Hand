"""Produce a fixed, versioned set of observed FK references, excluding task outcomes.
No calibration, target pose or action plan is transferred to a new task.
"""
import gzip
import hashlib
import json
from pathlib import Path

from rsi3_harness.diagnostics import Journal
from rsi3_harness.track_review import compare_tracking

HERE=Path(__file__).resolve().parents[1]
OUT=HERE/'rsi3_harness/recorded_tracking.json'
GRAPH='8022fb53f9d73d35ec6f15d92d7d9f8046c30ff7e98a0df35ff38eb42e5b9344'


def read(p):
    return json.loads(p.read_bytes())


def tools(slot):
    if (slot/'vault.json').is_file():
        index=read(slot/'vault.json')
        raw=gzip.decompress((slot/'tools.json.gz').read_bytes())
        if hashlib.sha256(raw).hexdigest()!=index['files']['job/receipt/tools.json']:
            raise ValueError('closed tools changed')
        return json.loads(raw)
    return read(slot/'job/receipt/tools.json')


def generate():
    rows=[]
    counts=dict(moves=0,blocked=0,completed=0,unmatched=0)
    for i in range(1,84):
        if i in (63,67):
            continue
        slot=HERE/'runs'/f'r3-m{i:04d}-17203'
        b=read(slot/'binding.json')
        if (read(slot/'release.json')['graph']!=GRAPH or
                read(slot/'scope-closed.json')['scoped_authorizations'][0]['enabled'] is not False):
            raise ValueError('not a closed S0 sample')
        j=Journal(slot.name,b['program'],b['task'])
        before=None
        for t in tools(slot):
            out=t['output']
            after=out['observation']
            row=j.record(t['skill'],t['args'],out,before,after)
            before=after
            if row['tool']!='move_bimanual':
                continue
            counts['moves']+=1
            if not row['matched_preview']:
                counts['unmatched']+=1
                continue
            info=row['tracking']
            if info['status']=='geometry_ok_tracking_blocked':
                counts['blocked']+=1
                result='obstructed'
            elif info['status']=='completed':
                counts['completed']+=1
                result='completed'
            else:
                continue
            for feature in info['request_features']:
                if (not feature['measured_relative'] or feature['segment']!=1 or
                        feature['rotation_base_rad'] is None or feature['delta_base_m'] is None):
                    continue
                side=feature['side']
                if result=='obstructed' and (info['side']!=side or info['segment']!=feature['segment']):
                    continue
                terminal=info['terminal'][side]['reported']
                if not terminal or any(terminal.get(k) is None for k in ('mm','deg')):
                    continue
                rows.append(dict(feature=feature,result=result,source=[slot.name,row['sequence']],
                                 residual={k:terminal[k] for k in ('mm','deg')},
                                 position_limit=info['position_limit'],rotation_limit=info['rotation_limit']))
    return dict(schema='observed-tracking-context/1',scope='development_only',graph=GRAPH,
                counts=counts,examples=rows,policy_adjustment=False,motion_authorized=False)


def verify(write=False):
    profile=generate()
    payload=(json.dumps(profile,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()
    if write:
        OUT.write_bytes(payload)
    if OUT.read_bytes()!=payload:
        raise ValueError('historical tracking profile changed')
    print(profile['counts'],len(profile['examples']),'comparable arm records')
    for ex in profile['examples']:
        if ex['result']=='obstructed':
            rest=[x for x in profile['examples'] if x['source']!=ex['source']]
            print('leave-one-call-out',ex['source'],compare_tracking(ex['feature'],rest)['coverage'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    verify(p.parse_args().write)
