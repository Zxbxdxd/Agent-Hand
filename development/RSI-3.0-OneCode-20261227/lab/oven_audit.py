"""Audit original receipts plus the version-bound simulation Harness when present."""
import gzip
import hashlib
import json
import re

if __package__:
    from .audit import check as original_check, read, require, sha
else:
    from audit import check as original_check, read, require, sha


def archived(slot):
    """Verify the compact local index. Full A4 recheck is explicit."""
    v=read(slot/'vault.json')
    a,files=v['archive'],v['files']
    require(re.fullmatch(r'r3-m[0-9]{4}-[0-9]{5}',slot.name) and slot.name==a['run'] and
            a['schema']=='rsi3-cam4-archive/1' and a['verified'] is True and
            a['path']=='/shared/zxb-1/runtime/rsi-code/checks/rsi3-oven-evidence-20261227/'+slot.name+'.tar.gz'
            and a['count']==len(files) and hashlib.sha256(json.dumps(files,sort_keys=True,
            separators=(',',':')).encode()).hexdigest()==a['file_digest'],'A4 file manifest')
    for name,expected in files.items():
        if name.startswith('job/'):
            continue
        require('/' not in name and name not in ('','..','.') and not (slot/name).is_symlink()
                and sha(slot/name)==expected,'A4 local evidence: '+name)
    require(a['closed']==files['job/receipt/closed.json'] and
            a['binding']==files['binding.json'] and
            hashlib.sha256(gzip.decompress((slot/'tools.json.gz').read_bytes())).hexdigest()
            ==files['job/receipt/tools.json'],'closed receipt or public tools differ')
    if 'stance-hints.jsonl' in files:
        require(files['stance-hints.jsonl']==files['job/receipt/stance-hints.jsonl'],'hint log changed')
    state=read(slot/'scope-closed.json')['scoped_authorizations'][0]
    audit=read(slot/'offline-audit.json')
    require(state['enabled'] is False and state['scope']==slot.name==audit['run'] and
            audit['candidate']==read(slot/'binding.json')['program'],'A4 trial identity')
    return audit


def check(slot):
    if (slot/'vault.json').is_file():
        return archived(slot)
    result=original_check(slot)
    binding=read(slot/'binding.json')
    path=slot/'job/candidate.json'
    doc=read(path) if path.is_file() else {}
    if 'development_stage' in binding or 'development_stage' in doc:
        require(doc.get('development_stage')==binding.get('development_stage') and
                sha(slot/'parent_assemble.py')==binding['parent_assembly'] and
                doc['development_stage']['goal']=='right_lift_hold' and
                doc['development_stage']['full_rubric_retained'] is True,
                'changed stage or assembly')
    if 'diagnostic_harness' in binding or 'diagnostic_harness' in doc:
        from pathlib import Path
        import sys
        if not __package__:
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from rsi3_harness.sim_log import verify_log
        if binding['task']=='putin_oven2':
            require(binding['diagnostic_harness']==doc['diagnostic_harness'] and
                    binding['feedback_policy']==doc['feedback_policy'],'unbound development extensions')
        profile=binding['feedback_policy']
        require(sha(slot/'feedback.py')==profile['source_sha256'] and
                all(profile[k] is False for k in ('foot_force_feedback','foot_force_estimation',
                      'pressure_admission','force_derived_readiness')),'unexpected force feedback')
        if result.get('classification')=='development_only':
            verify_log(slot,binding,read(slot/'job/receipt/tools.json'))
    if 'approach_harness' in doc or 'approach_harness' in binding:
        require(binding['task']=='putin_oven2' and doc['approach_harness']==binding['approach_harness']
                and sha(slot/'approach.py')==doc['approach_harness']['source_sha256'],
                'simulation Harness binding')
        if 'assembly_extension' in binding:
            require(sha(slot/'assemble.py')==binding['assembly_extension'] and
                    sha(slot/'trial_base.py')==binding['launcher_base'],'simulation host extension')
        if 'archive' in binding:
            require(binding['archive'] in ('A4','local','A4-project') and
                    all(sha(slot/path)==binding[key] for path,key in [
                        ('oven_vault.py','vault_host'),('a4_store.py','vault_server'),
                        ('disk_budget.py','vault_policy')]),'archive implementation')
        if 'observations' in binding or 'observation_harness' in doc:
            from pathlib import Path
            sensors=doc['observation_harness']
            release=read(slot/'release.json')
            require(sensors['modules']==binding['observations'] and
                    sensors['motion_authorized'] is False and sensors['historical_fk'] is False and
                    binding['worker_base']==sensors['base_worker']==binding['changes']['rsi_oven2/worker.py']['before']
                    and release['files']['rsi_oven2/worker.py']==binding['changes']['rsi_oven2/worker.py']['after']
                    and all(sha(slot/Path(key).name)==digest==release['files'][key]
                            for key,digest in sensors['modules'].items()),'observation sources')
            if 'transit_palms' in binding or 'transit_palms' in doc:
                require(doc['transit_palms']==binding['transit_palms'],'task reference not bound')
            if 'task_input_sha' in binding:
                require(sha(slot/'task-input.json')==binding['task_input_sha']==release['files']['rsi_oven2/task-input.json']
                        and read(slot/'task-input.json')==dict(schema='onecode-transit-palms/1',
                              selector=binding['task'],program_version=binding['program'],
                              tool_contract=doc['dependencies']['tool_contract'],transit_palms=doc['transit_palms']),
                        'task data and submitted program differ')
            if 'rsi_oven2/separation.py' in sensors['modules']:
                parent_path=Path(__file__).resolve().parents[3]/'data/validation/onecode-a4-putin-oven2/records/sim25w/release.json'
                parent=read(parent_path)
                require(sha(parent_path)==binding['original'] and
                        all(parent[k]==release[k] for k in ('graph','models','seeds','runtime','control','demo')),
                        'different controller, demonstration or model')
                exceptions={'rsi_oven2/worker.py','rsi_oven2/dual.py','rsi_oven2/__init__.py','frame.sh','entry.py'}
                if 'natural_start' in binding:
                    from lab.natural_start import verify_pose
                    verify_pose(slot,parent_path.parent)
                    exceptions.add('rsi_oven2/layout.py')
                require(all(v==release['files'][k] for k,v in parent['files'].items() if k not in exceptions)
                        and all(binding['changes'][k]==dict(before=parent['files'][k],after=release['files'][k])
                                for k in exceptions),'non-planning file differs')
    return result
