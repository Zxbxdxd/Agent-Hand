"""Read-only post-run checks. Uses raw public tool receipts, final results and native logs.
No values from a physical trace are available to the task program.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
if __package__:
    from .distance import chair_travel
else:
    from distance import chair_travel

HERE = Path(__file__).resolve().parents[1]
PARENT = HERE.parents[1]/'data/validation/onecode-a4-chair-20261224/deploy/allowlist'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(check, message):
    if not check:
        raise ValueError(message)


def version(doc):
    return hashlib.sha256(json.dumps(doc, ensure_ascii=False, sort_keys=True,
                          separators=(',',':'), allow_nan=False).encode()).hexdigest()


def check_program(slot, binding, report, req):
    """Compare the exact on-worker cell with the source at admission."""
    doc = read(slot/'job/candidate.json')
    require(version(doc) == read(slot/'job/runtime-config.json')['program'] and
            doc['dependencies']['controller'] == binding['release_sha'], 'runtime program')
    if report is not None:
        require(version(doc) == report['program_version'] == report['program'], 'runner program')
    require((slot/(binding['task']+'.py')).read_text() == doc['stages'][1]['cells'][0]['code'],
            'cell source differs from admitted program')
    doc['dependencies']['controller'] = binding['original']
    pretty = (json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    require(binding['program_file'] == hashlib.sha256(pretty).hexdigest() and
            version(doc) == binding['program'] == req['candidate_original'], 'original program')
    require(sha(slot/'trial.py') == binding['launcher'] and sha(slot/'a4_pool.py') == binding['supervisor']
            and sha(slot/'onecode.py') == binding['assembly'], 'host files')


def motion_readouts(phases, targets, position, speed):
    """Post-run diagnostics only. Joint rates come from feedback, not finite differences."""
    n = len(phases)
    require(targets.shape == position.shape == speed.shape and len(speed) >= n, 'joint feedback length')
    def summary(indices):
        result = dict(packets=int(len(indices)),seconds=len(indices)*.02,
                      peak_abs_dq_rad_s=float(np.max(np.abs(speed[indices]))),
                      rms_dq_rad_s=float(np.sqrt(np.mean(np.square(speed[indices])))))
        adjacent = indices[1:][np.diff(indices)==1]
        if adjacent.size:
            delta = np.abs(targets[adjacent]-targets[adjacent-1])
            result.update(peak_target_step_rad=float(delta.max()),
                          peak_measured_step_rad=float(np.abs(position[adjacent]-position[adjacent-1]).max()))
        return result
    selected = ('stance_settle','raise','secure','push','contact_settle','open','withdraw','hold')
    data = {k:summary(np.flatnonzero(phases==k)) for k in selected if k in phases}
    if n>=50 and np.all(phases[-50:]=='hold'):
        data['final_hold_1s'] = summary(np.arange(n-50,n))
    return data


def native(d, release):
    spec = read(d/'minimal.json')
    gains = read(d/'gains.json')
    manifest = read(PARENT/'inventory.json')
    k = 'cup/robot/robot37.json'
    require(sha(PARENT/'inventory.json') == release['runtime'] and sha(PARENT/k) == manifest[k], 'native profile')
    cfg = read(PARENT/k)
    require(cfg['graph_sha256'] == spec['graph'] == release['graph'], 'graph')
    require(gains['controller'] == release['control'] and
            all(spec[k] == v for k,v in release['control'].items()), 'control manifest')
    require(spec['owner']=='Metatron' and spec['body_dofs']==29 and spec['fingers']=='Revo2'
            and not spec['arm_servo'] and not spec['auxiliary_torque'] and spec['feedback']=='five_point_only'
            and spec['pd']=='graph_native' and spec['ik']=='preview_only' and spec['history']=='submitted'
            and spec['ort'][0]=='CUDAExecutionProvider', 'native contract')
    imports = read(d/'control-imports.json')
    for name in ('rsi_sim2real.native_plant', 'rsi_sim2real.metatron_walk', 'rsi_sim2real.minimal',
                 'rsi_sim2real.tracking', 'planted_host'):
        key = name.replace('.', '/') + '.py'
        require(imports[name]['sha256'] == release['files'][key]
                and imports[name]['path'].endswith('/'+release['pool']+'/sources/'+release['version']+'/'+key),
                'worker import: '+name)
    with np.load(d/'native-control.npz', allow_pickle=False) as z:
        p, raw, history, end, span = (z[k] for k in ('packets', 'raw', 'previous_actions', 'last_submitted', 'span'))
    with np.load(d/'trajectory.npz', allow_pickle=False) as z:
        controls, refs, phases = z['controls'], z['refs'], z['phases']
        loads = z['loads'] if 'loads' in z.files else None
    n = len(p)
    require(n > 0 and p.shape == (n,161) and raw.shape == history.shape == (n,29)
            and all(np.isfinite(x).all() for x in (p, raw, history, controls, refs, end)), 'shape or numeric')
    require(n == spec['inferences'] and n == sum(spec['phase_counts'].values()), 'inference count')
    require(spec['actor_hz']==50 and gains['step']==.0025 and spec['actuation_ms']==5., 'clock')
    require(np.allclose(np.diff(p[:,0]),.02,atol=1e-8,rtol=0.), 'packet clock')
    cmd, kp, kd, q, dq = (p[:,i:i+29] for i in range(1,146,29))
    c = cfg['control']
    for key, conf, col in [('kp','stiffness',kp),('kd','damping',kd)]:
        require(np.array_equal(c[conf],gains[key]) and np.all(col.astype('f') == np.array(gains[key],'f')), 'gains')
    previous = np.vstack([q[:1],cmd[:-1]])
    require(np.array_equal(history, ((previous-c['pd_action_offset'])/c['action_scale']).astype('f')),
            'submitted action history')
    require(int(np.any(raw != cmd, axis=1).sum()) == spec['limited'], 'limit count')
    require(controls.ndim == 2 and controls.shape[1]==41 and len(controls)==spec['substeps'], 'actuator records')
    require(len(refs)==len(phases) <= n and np.array_equal(refs[:,:29],cmd[:len(refs)]), 'references')
    if not spec['incomplete'] and not spec['fault'] and not spec.get('terminal_motor_step'):
        require(len(controls)==n*8 and len(refs)==n==spec['committed']
                and np.array_equal(end.ravel(),p[-1,1:88])
                and dict(Counter(phases)) == spec['phase_counts'], 'complete packet accounting')
    # At the first 2.5 ms substep in each 20 ms interval, native actuator
    # latency still holds the previous submitted target. Only these samples
    # have separate q and dq readouts suitable for independent reconstruction.
    first = controls[::8,:29]
    expected = (kp*(previous-q)-kd*dq)/np.asarray(gains['gear'])
    err = np.abs(expected[:len(first)]-first)
    audit = dict(inferences=n, packets_committed=spec['committed'], motor_steps=len(controls),
                 complete_trace=not bool(spec.get('terminal_motor_step') or spec['incomplete'] or spec['fault']),
                 limited_packets=spec['limited'], graph=spec['graph'], gains='native_fp32',
                 submitted_history_equal=True, body_references_equal=True, first_substeps_checked=len(first),
                 first_substep_unclipped_max_error=float(err.max()) if err.size else None,
                 unmatched_first_substep_axes=int((err > 1.e-7).sum()), motor_steps_per_packet=8,
                 terminal=(spec.get('terminal_motor_step') or {}).get('reason'), fault=spec['fault'],
                 joint_feedback=motion_readouts(phases,cmd,q,dq))
    if loads is not None:
        require(loads.ndim==2 and loads.shape[1]==2 and np.isfinite(loads).all(), 'load log')
        byphase = {}
        for phase in ('stance_settle','secure','push','contact_settle','open','withdraw','hold'):
            vals = loads[:len(phases)*8][np.repeat(phases == phase,8)]
            if len(vals):
                byphase[phase] = dict(samples=len(vals), both_positive=int((vals.min(1)>0).sum()),
                                      total_positive=int((vals.sum(1)>0).sum()),
                                      median_N=np.median(vals,axis=0).round(1).tolist())
        audit['measured_soles'] = byphase
    return audit


def check(slot):
    job = slot/'job'
    d = job/'receipt'
    release, binding = read(slot/'release.json'), read(slot/'binding.json')
    interrupted = read(slot/'interrupted.json') if (slot/'interrupted.json').is_file() else None
    report = None if interrupted else read(job/'report.json')
    req = read(job/'request.json')
    check_program(slot, binding, report, req)
    closed = read(d/'closed.json')
    att = read(d/'binding.json')
    require(sha(slot/'release.json') == binding['release_sha'] == closed['plan'] == req['source_sha256']
            and att['request']==req and att['episode']==closed['episode'], 'binding')
    require(sha(slot/'inventory.json')==release['inventory']==att['inventory'], 'inventory')
    for k,v in closed['files'].items():
        p = d/k
        require(p.resolve().is_relative_to(d.resolve()) and p.is_file() and not p.is_symlink()
                and sha(p)==v, 'receipt digest: '+k)
    require(read(slot/'scope-closed.json')['scoped_authorizations'][0]['enabled'] is False, 'open scope')
    if interrupted:
        require(interrupted['run']==binding['run'] and interrupted['scope_enabled'] is False
                and interrupted['worker_closed'] is True and interrupted['resume'] is False
                and interrupted['accepted'] is None and interrupted['classification']=='interrupted',
                'unconfirmed interruption')
        return dict(interrupted, episode=closed['episode'], receipt_files=len(closed['files']),
                    candidate=binding['program'], native=native(d,release),
                    worker_error=read(d/'result.json').get('error'))
    require(report['worker_exit_code']==0 and not report['independent_frozen']
            and report['classification']=='development_only'
            and read(job/'terminal-audit.json') == report['reconciliation'],
            'incomplete/incorrect run classification')
    provider = [json.loads(row) for row in (slot/'provider.jsonl').read_text().splitlines()]
    require([row['phase'] for row in provider]==['staged','ready','closed'] and
            all(row['pool']==release['pool'] for row in provider) and provider[-1]['provider_exit']==0, 'provider closure')
    result, tools = read(d/'result.json'), read(d/'tools.json')
    require(not result['robot_output'] and not result['restores'] and result['simulation_only']
            and result['unassisted'] and not req['model'] and len(tools)==result['commands'], 'task conditions')
    if report['reconciliation']['status'] != 'RECONCILED':
        # A worker may have closed normally after the caller was interrupted.
        # Preserve both views. Never infer an RPC acknowledgement from the worker archive.
        terminal = report['reconciliation']
        require(terminal['status']=='UNKNOWN' and terminal['physical']['unresolved']
                and report['accepted'] is False and not report['timed_accepted']
                and not terminal['replayed'], 'unaccounted RPC state')
        return dict(run=binding['run'], task=binding['task'], seed=req['seed'], candidate=binding['program'],
                    episode=closed['episode'], receipt_files=len(closed['files']),
                    classification='unreconciled', reconciliation=terminal,
                    program_status=report['status'], accepted=None, timed_accepted=None, resume=False,
                    host_exception=((report.get('failure') or {}).get('details') or {}).get('exception'),
                    last_worker_tool=tools[-1]['skill'] if tools else None,
                    last_worker_status=tools[-1]['output'].get('status') if tools else None,
                    worker_measurements={k:result[k] for k in ('simulation_s','commands','both','samples',
                        'first_gap_s','wheel_m','seat_m','stopped','gates') if k in result},
                    native=native(d,release), gpu_idle_on_close=provider[-1]['gpu_idle'])
    status = {}
    interrupted_tool = None
    eventfile = job/'evidence/events.jsonl'
    if eventfile.exists():
        with eventfile.open(encoding='utf-8') as events:
            for line in events:
                row = json.loads(line)
                if row.get('kind') == 'cell_execution':
                    status = row.get('result',{}).get('context',{}).get('outcome') or status
                if row.get('kind')=='atomic_exception' and row.get('exception')=='UnitFailure: motion_declined':
                    reply = row.get('response') or {}
                    interrupted_tool = dict(tool=row['name'],status=reply.get('status'),
                        physical_state_changed=reply.get('physical_state_changed'), reason=reply.get('reason'))
    data = dict(run=binding['run'], task=binding['task'], seed=req['seed'], candidate=binding['program'],
                episode=closed['episode'], receipt_files=len(closed['files']), program_status=report['status'],
                task_success=report['task_success'], accepted=report['accepted'], timed_accepted=report['timed_accepted'],
                classification=report['classification'], method_verified=report.get('method_verified'),
                attempts=1, simulation_s=round(result['simulation_s'],3), elapsed_s=read(job/'service-times.json')['full_s'],
                outcome=status, failure_kind=(report.get('failure') or {}).get('kind'),
                skill_counts=dict(Counter(t['skill'] for t in tools)), tilt=result['tilt'], stopped=result['stopped'],
                independent_metrics={k:result[k] for k in ('gates','wheel_m','seat_m','both','samples','by_side',
                    'stable_hold_s','park_center','contact_free','first_gap_s','success','failure',
                    'accepted','method_success','method_evidence','under','ground') if k in result},
                native=native(d,release), gpu_idle_on_close=provider[-1]['gpu_idle'])
    if interrupted_tool is not None:
        data['runner_motion_decline']=interrupted_tool
    if binding['task'] == 'chair_push':
        data['engineering_distance'] = chair_travel(result)
        data['contact_incidents'] = read(d/'contact-audit.json')['records']
        final = read(d/'parking.json')['final']
        data['parking_desk_contact'] = bool(final['desk']) if isinstance(final.get('desk'),list) else None
    return data


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('slot',type=Path)
    args=cli.parse_args()
    record=check(args.slot.resolve())
    print(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False))
