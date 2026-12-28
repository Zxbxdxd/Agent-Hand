"""Versioned Harness for a single CAM4 simulation. Chair delivery stays byte-identical."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time

from lab.trial import (LAB, HOME, DEVICE, RESEARCH, SERVER, TASKS, data_hash, parse,
                       read, require, runtime, save, scope, sha, terminate, text)
from . import wiring, DEADLINE
from .wiring import WORKER, WORKER_SHA, OBSERVATIONS, observation_worker, sensor, CAD, CAD_SHA, cad_preview
from lab.oven_pool import INPUT,input_bytes
from rsi3_harness import feedback,sim_log
from lab import natural_start

OVEN_REQUEST = None


def plan(args):
    import onecode
    from rsi3_harness import approach
    from . import assemble
    require(args.slot[0]=='m', 'CAM4 slot required')
    task = TASKS['m']
    milestone=os.environ.get('RSI3_OVEN_PHASE')
    require(milestone==wiring.GOAL and milestone in ('right_lift_hold','complete_oven'),'unbound simulation goal')
    require(OVEN_REQUEST and args.slot==wiring.PROFILE["slot"]
            and args.seed==wiring.PROFILE["seed"],"unregistered single oven trial")
    program, files = assemble.artifacts(task)
    for p, doc in files.items():
        require(read(p) == doc, 'stale source or dependency: rerun verify.sh')
    require(args.version in (None, program.version) and (args.mode == 'plan' or args.version),
            'program digest required for admission')
    folder_name, version, origin, pin, _, _ = onecode.PROFILES[task]
    pool = 'onecode-mc23-r3' + args.slot
    folder = onecode.DATA/folder_name
    source = folder/'records'/version
    release = json.loads(onecode.checked(source/'release.json', pin))
    extra = dict(approach_harness=approach.contract(), simulation_request=OVEN_REQUEST,
                 observations=OBSERVATIONS,worker_base=WORKER_SHA,
                 transit_palms=program.document['transit_palms'],
                 assembly_extension=sha(Path(assemble.__file__)),launcher_base=sha(LAB/'trial.py'))
    extra.update(review_sources=assemble.pins(),profile_sha256=sha(wiring.VARIANT/'profile.json'))
    storage=os.environ.get('RSI3_OVEN_ARCHIVE','local')
    require(storage=='A4-project','remote archive required')
    require(storage in ('local','A4','A4-project'),'unexpected archive mode')
    extra.update(archive=storage,vault_host=sha(LAB/'oven_vault.py'),vault_server=sha(LAB/'a4_store.py'),
                 vault_policy=sha(HOME.parents[1]/'src/rsi_code/disk_budget.py'))
    require(program.document.get('approach_harness')==extra['approach_harness'],'Harness version')
    extra['diagnostic_harness']=sim_log.contract(expose=True)
    extra['oven_goal']=milestone
    if milestone=='right_lift_hold':
        extra.update(development_stage=program.document['development_stage'],
                     parent_assembly=sha(HOME/'rsi3_harness/assemble.py'))
    extra['tracking_graph']=release['graph']
    require(read(HOME/'rsi3_harness/recorded_tracking.json')['graph']==release['graph'],'tracking evidence graph')
    require(program.document.get('diagnostic_harness')==extra['diagnostic_harness']
            and program.document.get('feedback_policy')==feedback.contract(),'diagnostic or kinematic policy mismatch')
    extra.update(feedback_policy=feedback.contract(),
                 feedback_verified_sources=feedback.check_sources(source,release,task,
                     program.document['stages'][1]['cells'][0]['code']))
    deploy = folder/'deploy'
    inventory = read(deploy/'inventory.json')
    require(args.seed in release['seeds'][task] and release['device'] == DEVICE, 'seed/device binding')
    changes = {}
    # Rebind the private pool first. Then attach only the named
    # observation helpers, retaining the original physical checks.
    for path, key, index in ((deploy, 'worker_env.sh', inventory),
                             (source, 'frame.sh', release['files']),
                             (source, 'entry.py', release['files']),
                             (source, 'rsi_oven2/__init__.py', release['files'])):
        require(key in index,'missing file in release')
        blob = onecode.checked(path/key, index[key])
        require(blob.count(origin.encode()) == 1, 'pool literal mismatch')
        new = blob.replace(origin.encode(), pool.encode())
        changes[key] = {'before': index[key], 'after': data_hash(new)}
        index[key] = data_hash(new)
    original=onecode.checked(source/WORKER,WORKER_SHA)
    require(release['files'][WORKER]==WORKER_SHA,'unexpected worker')
    worker=observation_worker(original,extra['transit_palms'])
    changes[WORKER]=dict(before=WORKER_SHA,after=data_hash(worker))
    release['files'][WORKER]=data_hash(worker)
    planner=cad_preview(onecode.checked(source/CAD,CAD_SHA))
    require(release['files'][CAD]==CAD_SHA,'unexpected planner')
    changes[CAD]=dict(before=CAD_SHA,after=data_hash(planner))
    release['files'][CAD]=data_hash(planner)
    require(INPUT not in release['files'],'reserved input collision')
    extra['tool_contract']=program.dependencies['tool_contract']
    blob=input_bytes(program.version,task,extra['tool_contract'],extra['transit_palms'])
    extra['task_input_sha']=release['files'][INPUT]=data_hash(blob)
    for key,digest in OBSERVATIONS.items():
        require(key not in release['files'] and
                data_hash(wiring.modules()[key].encode())==digest,'observer binding')
        release['files'][key]=digest
    if milestone:
        extra['natural_start']=natural_start.bind(task,source,release,changes)
    release.update(pool=pool, inventory=data_hash(text(inventory).encode()))
    release_digest = data_hash(text(release).encode())
    run = 'r3-' + args.slot + '-' + str(args.seed)
    candidate_sha = sha(wiring.VARIANT/'onecode.json')
    binding = dict(task=task, pool=pool, source=version, seed=args.seed, run=run, attempts=1,
                   mode='program_development', physical_validation=True, frozen_validation=False,
                   robot_output=False, automatic_dispatch=False, restore=False, simulation_only=True,
                   model=False, model_api=False, original=pin, release_sha=release_digest, changes=changes,
                   program=program.version, program_file=candidate_sha, server='A4', gpu=DEVICE['index'],
                   agent_turns=0, scene_truth=False, owner=program.dependencies['owner'],
                   launcher=sha(Path(__file__)), supervisor=sha(LAB/'oven_pool.py'), assembly=sha(HOME/'onecode.py'), **extra)
    if milestone:
        binding['supervisor']=data_hash(wiring.supervisor())
    return binding, text(inventory), text(release), program


def execute(binding, program, release, out, authorize, provider, monitor):
    from rsi_onepass_a4 import owner
    from rsi_oven2.routing import Route
    from rsi_oven2 import public as oven, POOL
    from rsi_code.contracts import clone, Program
    from rsi_code.execution_budget import ExposureGuard, ExecutionCircuitBreaker, Schedule
    from rsi_code.experiment_access import guard_executor, audit_document
    from rsi_code.executor import RpentExecutor
    from rsi_code.runner import Runner
    from rsi_code.store import Store
    from rsi_code.reconciliation import reconcile_run
    from rsi_sim2real.io import save as save_result
    from types import SimpleNamespace
    from traceback import print_exc

    name = binding['task']
    manifest = json.loads(release)
    # The A4 sensor/plant protocol calls all no-agent single executions
    # 'validate'. This is an unsealed engineering run; never a holdout.
    req = dict(mode='validate', source=binding['source'], source_sha256=binding['release_sha'],
               task=name, run=binding['run'], seed=binding['seed'], simulation_only=True, physics='mujoco',
               restore=False, model=False, model_sha=manifest['models'][name],
               candidate_original=program.version, classification='development_only')
    ctx = SimpleNamespace(SERVER=SERVER/binding['pool'], POOL=binding['pool'], authorize=authorize)
    require(name==TASKS['m'],'CAM4 contract required')
    require(binding['feedback_policy']==feedback.contract(),'feedback boundary changed')
    diagnostics=sim_log.SimulationLog(binding,monitor.parent)
    host, interface = Route().experiment, oven.current(req, pool=POOL)
    from rsi3_harness.approach import contract, guide
    require(contract()==binding['approach_harness'], 'changed approach Harness')
    task, _, api, demo = interface
    deps = host.dependencies(req['source_sha256'], req['model_sha'], task, api)
    require(dict(program.dependencies, controller=req['source_sha256']) == deps, 'unexpected binding change')
    doc = clone(program.document)
    doc['dependencies'] = deps
    audit_document(doc)
    bound = Program(doc)
    save(out/'request.json', req)
    save(out/'candidate.json', doc)
    save(out/'runtime-config.json', dict(model=None, program=bound.version, identity=deps, classification='development_only',
        original=program.version, task=task, execution_policy=doc['execution_policy'], endpoint=str(ctx.SERVER)))
    report = dict(status='starting', accepted=False, mode='development_only', seed=req['seed'],
                  robot_output=False, timed_accepted=None, independent_frozen=False)
    circuit = (ExecutionCircuitBreaker.from_options(preview_bimanual_limit=80) if demo
               else ExecutionCircuitBreaker.from_options())
    class ScopedBackend(host.Backend):
        def call(self, name, **kw):
            authorize()
            require(provider.poll() is None, 'sensor stopped')
            if binding.get('natural_start') and self.sequence==1:
                require(read(monitor.parent/'first-frame-posture.json')['measured_natural'],
                        'first frame does not confirm natural arm posture')
            weight = circuit.before(name)
            circuit.charge(name, weight)
            before = self.obs
            try:
                reply = super().call(name, **kw)
            except Exception:
                diagnostics.fault(name,kw,before)
                raise
            self.obs=feedback.observation(self.obs)
            if self.sequence==1:
                save(monitor.parent/'first-frame-posture.json',natural_start.measure(self.obs['robot']))
            reply=feedback.reply(reply,self.obs)
            # Only the public tool response and measured states are used.
            reply = guide(name,kw,reply,self.obs,before)
            reply = diagnostics.observe(self.sequence,name,kw,reply,before,self.obs,self.timing[-1]['wall_s'],
                    context=sim_log.budget_context(circuit,self.timing,name,task.get('soft_demo_s') if demo else None))
            # RPent captures stdout until cell completion. Mirror only public
            # per-call results for progress; never read ahead into the plant.
            with monitor.open('a') as log:
                v = self.obs.get('vision') or {}
                row = dict(sequence=self.sequence, tool=name, status=reply.get('status'),
                           kinematic=feedback.evidence(self.obs),
                           sim_s=round(self.obs['time_s'], 3), wall_s=round(self.timing[-1]['wall_s'], 3),
                           reason=reply.get('reason') or reply.get('error'))
                if name == 'observe':
                    if reply.get('native_left_depth'):
                        row['native_left_depth']=reply['native_left_depth']
                    reg = v.get('registered')
                    if isinstance(reg,dict):
                        row.update(visible=[k for k,r in reg.items()
                                   if r.get('pose_source')=='current' and r.get('frame_id')==v.get('frame_id')],
                                   issue={k:t.get('reason') for k,t in (v.get('targets') or {}).items()
                                          if t.get('reason')})
                    else:
                        g = v.get('guidance') or {}
                        row.update(visible=reg,issue=v.get('reason'),range_m=g.get('range_m'),side_m=g.get('side_m'))
                if name == 'change_stance':
                    row.update(actual=reply.get('actual_xy_m'), turn=reply.get('actual_yaw_rad'))
                    if reply.get('stance_sweep_hint'):
                        row['sweep_hint']=reply['stance_sweep_hint']
                    if reply.get('transit_input'):
                        row['transit_input']=reply['transit_input']
                if name=='register_support_surface' and reply.get('worktop'):
                    row['worktop']=reply['worktop']
                if name in ('generate_grasps','register_support_surface'):
                    row.update(found=reply.get('found'))
                    if name=='generate_grasps':
                        row.update(feasible=sum(c.get('feasible') is True for c in reply.get('candidates') or []))
                        advisory=(reply.get('grasp_guidance') or {}).get('approach')
                        if advisory:
                            row.update(approach=advisory)
                        if reply.get('entry_guidance'):
                            row['entry_guidance']=reply['entry_guidance']
                if name == 'preview_bimanual':
                    a = reply.get('assessment') or {}
                    row.update(feasible=a.get('feasible'), predicted_tilt=a.get('max_tilt_deg'), issues=a.get('issues'))
                    if a.get('wrist_separation'):
                        row['wrist_separation']=a['wrist_separation']
                if name == 'move_bimanual':
                    row['execution'] = reply.get('execution_status')
                if reply.get('approach_motion'):
                    row['approach_motion']=reply['approach_motion']
                if reply.get('approach_preview'):
                    row['approach_preview']=reply['approach_preview']
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
                if binding['archive']=='A4-project':
                    print('STEP',self.sequence,name,reply.get('status'),row.get('issues') or '',
                          (row.get('approach') or {}).get('transition',''),
                          (row.get('approach') or {}).get('shortfall_m',''),row.get('actual') or '',
                          (row.get('worktop') or {}).get('cup_setback_m',''),
                          (row.get('sweep_hint') or {}).get('status',''),
                          row.get('reason') or '',file=sys.stderr,flush=True)
            return reply

    worker = backend = None
    try:
        authorize()
        worker = owner.start(ctx, out, req)
        backend = ScopedBackend(out, worker, req, ctx, interface)
        require(backend.identity == deps, 'backend identity')
        backend.obs=feedback.observation(backend.obs)
        save(monitor.parent/'post-initialization.json',natural_start.measure(backend.obs['robot']))
        save(out/'initial-feedback.json',feedback.evidence(backend.obs))
        runner = Runner(backend, guard_executor(RpentExecutor(out/'cells')), Store(out/'evidence', compact=True))
        runner.exposure_guard = ExposureGuard()
        circuit.begin()
        t0 = time.monotonic()
        report.update(runner.run(bound, mode='frozen'))
        report.update(runtime_wall_s=time.monotonic()-t0, admission=circuit.snapshot())
        circuit.check()
    except Exception as exc:
        print_exc()
        report.update(status='error', error=type(exc).__name__ + ': ' + str(exc)[:240])
    finally:
        if backend:
            try:
                backend.close()
            except Exception as exc:
                print_exc()
                report.update(status='error', error='shutdown ' + str(exc)[:220])
        if worker and worker.poll() is None:
            if not worker.stdin.closed:
                worker.stdin.close()
            worker.wait(timeout=200)
        report.update(worker_exit_code=None if worker is None else worker.returncode,
                      reconciliation=reconcile_run(out), classification='development_only')
        save(out/'terminal-audit.json', report['reconciliation'])
        save_result(out/'execution.json', report)
    try:
        owner.collect(ctx, out)
        host.verify(out, req, report, task)
        report.update(independent_frozen=False, unsealed=True, classification='development_only')
        require(read(out/'receipt/binding.json')['request'] == req, 'request mismatch')
        if backend:
            rows = backend.timing
            dt = sum(max(x['physics_s'], x['wall_s']) for x in rows)
            gaps = max(0., report.get('runtime_wall_s', 0.) - sum(x['wall_s'] for x in rows))
            save(out/'service-times.json', dict(services=rows, elapsed_s=dt, gaps_s=gaps, full_s=dt+gaps))
            if demo:
                record = read(HOME.parents[1]/'data/validation/onecode-a4-putin-oven2/proof/demonstrations.json')[name]
                schedule = Schedule((0, record['duration_s']), video_sha256=record['video'])
                require(record['binding'] == demo.digest and schedule.duration == task['soft_demo_s'], 'demonstration')
                report.update(time_budget=schedule.describe(), elapsed_s=dt, full_elapsed_s=dt+gaps,
                              timed_accepted=bool(report['accepted'] and dt+gaps <= schedule.duration), time_policy='soft')
        save_result(out/'report.json', report)
        print('RESULT', {k: report.get(k) for k in ('status','accepted','timed_accepted','frames','moves',
                                                   'error','task_success','worker_exit_code')}, flush=True)
    except Exception as exc:
        owner.mark_unverified(out, req, exc)
        raise
    return report


def run(args, host_path, copy_pins):
    from rsi_code.disk_budget import reserve
    from lab.oven_vault import admission
    binding, inventory, release, program = plan(args)
    print('PLAN', json.dumps(binding, sort_keys=True), flush=True)
    if args.mode == 'plan':
        return 0
    runs = HOME/'runs'
    runs.mkdir(exist_ok=True)
    folder = runs/binding['run']
    require(RESEARCH.is_mount() and RESEARCH.stat().st_dev != HOME.stat().st_dev, 'independent host memory')
    with (runs/'serial.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not folder.exists(),'slot already used')
        project=binding['archive']=='A4-project'
        slot_marker=folder
        with reserve(RESEARCH) as scratch, admission(binding['run'],binding['archive']!='local',
                                                   ram_index=project) as (mirror,publish):
            require(shutil.disk_usage(RESEARCH).free > 9*(1 << 30), 'RAM working volume too small')
            if project:
                # No index, progress log or mirror is written to the
                # workstation's system volume. The original stop file on
                # that volume is still checked before every request.
                journal=host_path.parent/'journal'
                journal.mkdir(mode=0o700)
                folder=journal/binding['run']
            folder.mkdir(mode=0o700)
            save(folder/'admission.json', dict(host=scratch, evidence=mirror, local_host=copy_pins))
            save(folder/'binding.json', binding)
            data=input_bytes(binding['program'],binding['task'],binding['tool_contract'],binding['transit_palms'])
            require(data_hash(data)==binding['task_input_sha'],'changed task data')
            (folder/'task-input.json').write_bytes(data)
            (folder/'release.json').write_text(release)
            (folder/'inventory.json').write_text(inventory)
            # Archive both the launcher and its unmodified base. Keep
            # trial.py as the name of the launcher in historical receipts.
            snapshots = {
                'trial.py':(Path(__file__),binding['launcher']),
                'trial_base.py':(LAB/'trial.py',binding['launcher_base']),
                'feedback.py':(HOME/'rsi3_harness/feedback.py',binding['feedback_policy']['source_sha256']),
                'onecode.py':(HOME/'onecode.py',binding['assembly']),
                'assemble.py':(wiring.HERE/'assemble.py',binding['assembly_extension']),
                'a4_pool.py':(LAB/'oven_pool.py',binding['supervisor']),
                'oven_vault.py':(LAB/'oven_vault.py',binding['vault_host']),
                'a4_store.py':(LAB/'a4_store.py',binding['vault_server']),
                'disk_budget.py':(HOME.parents[1]/'src/rsi_code/disk_budget.py',binding['vault_policy']),
                'approach.py':(HOME/'rsi3_harness/approach.py',binding['approach_harness']['source_sha256'])
            }
            snapshots.update(sim_log.snapshot(binding['diagnostic_harness']))
            wiring.snapshot(folder,binding,snapshots)
            if binding.get('development_stage'):
                snapshots.update({'assemble.py':(wiring.HERE/'assemble.py',binding['assembly_extension']),
                                  'parent_assemble.py':(HOME/'rsi3_harness/assemble.py',binding['parent_assembly'])})
            for name,(path,expected) in snapshots.items():
                shutil.copyfile(path, folder/name)
                require(sha(folder/name)==expected,'changed simulation evidence: '+name)
            source=wiring.VARIANT/'putin_oven2.py'
            shutil.copyfile(source,folder/source.name)
            require((folder/source.name).read_text()==program.document['stages'][1]['cells'][0]['code'],
                    'changed program evidence')
            out = host_path.parent / binding['run']
            out.mkdir(mode=0o700)
            try:
                with scope(host_path, binding, folder) as scope_check:
                    def authorize():
                        scope_check()
                        require(time.time()<DEADLINE-180 and not (wiring.HERE/'stop').exists(), 'expired or stopped')
                        require(not (slot_marker/'stop').exists() and not slot_marker.with_suffix('.stop').exists(),
                                'slot stopped')
                    authorize()
                    with sensor(folder, binding, inventory, release) as provider:
                        report = execute(binding, program, release, out, authorize, provider, folder/'progress.jsonl')
            finally:
                # Keep all evidence including failures. A mirror failure leaves
                # the RAM tree in place for manual evidence recovery.
                if publish:
                    from lab.oven_vault import submit
                    import gzip
                    side=out/'receipt/preflights.jsonl'
                    if side.is_file():
                        blob=gzip.compress(side.read_bytes(),mtime=0)
                        if len(blob)<1500000:
                            with (folder/'preflights.jsonl.gz').open('xb') as fh:fh.write(blob)
                    if (out/'report.json').is_file():
                        submit(folder,out,publish)
                    else:
                        print('Not dispatched, startup evidence retained',folder,flush=True)
                else:
                    dest = folder/'job'
                    shutil.copytree(out, dest)
                    require(all(sha(p) == sha(dest/p.relative_to(out)) for p in out.rglob('*') if p.is_file()),
                            'mirror does not match')
                    print('EVIDENCE', dest, flush=True)
            require(report['reconciliation']['status'] == 'RECONCILED', 'RPC mismatch')
            return 0 if report.get('accepted') else (2 if report['status'] == 'error' else 1)

