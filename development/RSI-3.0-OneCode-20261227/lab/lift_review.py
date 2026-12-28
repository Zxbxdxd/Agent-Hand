"""Post-run review of the cup milestone. No worker imports, actions or reclassification of the oven result."""
import argparse
import json
import math
import re
import numpy as np

from lab.audit import HERE, read, sha, require
from lab.oven_audit import check
from lab.tracking_history import tools
from rsi3_harness.diagnostics import effective_plan

OUTPUT=HERE/'analysis/resumed-20261227'


def reliable(row):
    output=row.get('output',{})
    return (output.get('completed') is True and output.get('status')=='completed'
            and not output.get('error') and not output.get('physical_lock')
            and not output.get('physical_state_unknown') and not output.get('stop_run'))


def measured(hand):
    fk=np.asarray(hand['fk'],float)
    diff=np.subtract(hand['command_rad'],hand['encoder_rad'])
    require(fk.shape==(4,4) and diff.shape==(6,) and np.isfinite(fk).all() and np.isfinite(diff).all(),
            'invalid hand measurements')
    return fk,float(min(max(diff[:2]),max(diff[2:])))


def current(row):
    if row['skill']!='observe' or not reliable(row):
        return None
    obs=row['output']['observation']
    v=obs['vision']
    match=[a for a in v['registered'].values() if a.get('cad')=='cup'
           and a['frame_id']==v['frame_id']==a['observation_id']==row['output']['observation_id']
           and a['frame_time_s']==a['depth_time_s']==v['frame_time_s']
           and a['pose_source']=='current' and a['calibration']=='current'
           and a['source']=='sam3_wapr_rgbd' and not v['stale']]
    return match[0] if len(match)==1 else None


def matched(rows,k):
    r=rows[k]
    if k<1 or rows[k-1]['skill']!='preview_bimanual' or not reliable(rows[k-1]):
        return False
    preview=rows[k-1]
    out=preview['output']
    a=out['assessment']
    return (a.get('feasible') is True and not a['issues'] and not a['arm_issues']
            and a['environment']['checked'] and not a['environment']['stale'] and not a['environment']['hits']
            and a['max_tilt_deg']<20 and a['com_margin_mm']>0 and a['capture_margin_mm']>0
            and effective_plan(preview['args'],out)==r['args'] and reliable(r)
            and r['output'].get('physical_state_changed') is True
            and r['output'].get('execution_status')=='completed'
            and r['output'].get('tracking',{}).get('stalled') is False
            and r['output'].get('registration_bindings')==out.get('registration_bindings'))


def evaluate(rows,report):
    method=report['independent_metrics'].get('method_evidence') or {}
    gates=dict(native_and_protection=(report['native']['body_references_equal']
                 and report['native']['submitted_history_equal'] and report['tilt']['within_limit'] is True
                 and not report['stopped']),independent_lift=method.get('lifted') is True,
                 complete_grasp=False,bound_lift=False,opposition=False,stable_fk=False,held_2s=False,
                 fresh_raised_cup=False,co_motion=False,door_not_started=False)
    result=dict(gates=gates,stage_accepted=False,independent_lift=method.get('lifted'),
                full_accepted=report['accepted'],timed_accepted=report['timed_accepted'],
                full_outcome=report['outcome'],public_calls=len(rows),scope='right_lift_hold_only')
    moves=[i for i,r in enumerate(rows) if r['skill']=='move_bimanual']
    grasp=next((i for i in moves if any(h.get('right',{}).get('candidate')
               for h in rows[i]['args']['segments'])),None)
    result['grasp_call']=None if grasp is None else grasp+1
    if grasp is None or not matched(rows,grasp):
        return result
    rp=rows[grasp]['args']['segments'][-1].get('right',{})
    cid=rp.get('candidate')
    offer=next((t for t in rows[:grasp] if t['skill']=='generate_grasps' and
                t['args']['object_id']=='cup' and t['args']['side']=='right'
                and any(c['id']==cid and c['feasible'] is True for c in t['output'].get('candidates',[]))),None)
    if not offer or rp.get('stage')!='squeeze':
        return result
    gates['complete_grasp']=True
    prior=current(next(t for t in reversed(rows[:grasp]) if t['skill']=='observe'))
    lift=next((v for v in moves if v>grasp),None)
    if not prior or not lift or not matched(rows,lift):
        return result
    path=next((t for t in rows[grasp+1:lift] if t['skill']=='rigid_hand_path'),None)
    if not path or path['args']['hands']!=['right'] or path['args']['object_id']!=prior['object_id']:
        return result
    reference=next((current(t) for t in rows[grasp+1:lift] if t['skill']=='observe'),None)
    if (not reference or reference['observation_id']!=path['args']['observation_id'] or
            path['output']['segments']!=rows[lift]['args']['segments']):
        return result
    gates['bound_lift']=True
    result.update(lift_call=lift+1,candidate=cid,pre_frame=prior['frame_id'])
    holds=rows[lift+1:lift+5]
    if len(holds)!=4 or not all(t['skill']=='hold' and reliable(t) and
            t['output']['physics_advanced'] is True and t['args']==dict(seconds=.52)
            and abs(t['output']['seconds']-.52)<1.e-6 for t in holds):
        return result
    samples=[]
    start=None
    for r in [rows[lift],*holds]:
        robot=r['output']['observation']['robot']
        hand,grip=measured(robot['hands']['right'])
        if start is None:
            start=hand
        delta=hand[:3,:3]@start[:3,:3].T
        samples.append(dict(time_s=robot['time_s'],opposition_rad=grip,
                    displacement_mm=float(1000*np.linalg.norm(hand[:3,3]-start[:3,3])),
                    angle_deg=float(np.degrees(np.arccos(np.clip(.5*(delta.trace()-1.),-1.,1.))))))
    result['hold_samples']=samples
    result['hold_s']=samples[-1]['time_s']-samples[0]['time_s']
    gates['held_2s']=result['hold_s']>=2.08-1e-6 and all(
            b['time_s']-a['time_s']>=.52-1.e-6 for a,b in zip(samples,samples[1:]))
    gates['stable_fk']=all(x['displacement_mm']<=20. and x['angle_deg']<=10. for x in samples)
    gates['opposition']=all(x['opposition_rad']>.012 for x in samples)
    after=rows[lift+5] if lift+5<len(rows) else {}
    if not after:
        return result
    high=current(after)
    if not high or not (high['object_id']==prior['object_id']==reference['object_id']
                    and len({high['frame_id'],prior['frame_id'],reference['frame_id']})==3):
        return result
    direction=np.asarray(high['world_T_object'])[:3,3]-np.asarray(prior['world_T_object'])[:3,3]
    motion=np.asarray(rows[lift]['output']['hand_readbacks'][-1]['right']['measured_delta_mm'])/1000.
    grip_pose,effort=measured(after['output']['observation']['robot']['hands']['right'])
    radius=prior['profile']['bounds'][1][0]
    result.update(height_m=float(direction[2]),post_frame=high['frame_id'],co_motion_error_m=float(np.linalg.norm(direction-motion)))
    gates['fresh_raised_cup']=bool(direction[2]>.052 and high['world_T_object'][2][2]>math.cos(math.radians(50))
                   and np.linalg.norm(grip_pose[:3,3]-np.asarray(high['world_T_object'])[:3,3])<.2 and effort>.012)
    gates['co_motion']=bool(.01<radius<.10 and result['co_motion_error_m']<=radius)
    gates['door_not_started']=not any('left' in seg and seg['left'].get('candidate')
                                   for v in moves if v<=lift+5 for seg in rows[v]['args']['segments'])
    result['stage_accepted']=all(gates.values())
    return result


def review(folder):
    require(re.fullmatch(r'r3-m[0-9]{4}-[0-9]{5}',folder.name),'not a microwave run')
    report=check(folder)
    binding=read(folder/'binding.json')
    f=binding['feedback_policy']
    require(binding['robot_output'] is binding['restore'] is binding['model'] is False
            and binding['simulation_only'] and not f['foot_force_feedback'] and not f['foot_force_estimation']
            and not f['pressure_admission'] and not f['force_derived_readiness']
            and binding['diagnostic_harness']['version']=='rsi3-diagnostics/1','unexpected motion profile')
    rows=tools(folder)
    result=evaluate(rows,report)
    result.update(run=folder.name,program=binding['program'],diagnostics=sha(folder/'diagnostics.jsonl'),
                  closure=read(folder/'vault.json')['archive']['closed'] if (folder/'vault.json').exists()
                  else sha(folder/'job/receipt/closed.json'))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    opt=parser.parse_args()
    r=review(HERE/'runs'/opt.run)
    (OUTPUT/(opt.run+'-lift.json')).write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print(opt.run,r['full_outcome'],r['grasp_call'],r['stage_accepted'],r['independent_lift'])
