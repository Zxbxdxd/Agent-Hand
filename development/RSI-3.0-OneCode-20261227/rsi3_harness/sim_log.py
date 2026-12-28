"""Common, pinned simulation-side evidence. Does not call the backend itself."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .diagnostics import Journal,VERSION
from .feedback import digest

HERE=Path(__file__).resolve().parent
HOST=('__init__.py','sim_log.py','diagnostics.py','track_review.py','outcome.py','feedback.py',
      'contact.py','visibility.py','entry_rank.py')
GEOMETRY=('probe.py','entry_geometry.py','recorded_tracking.json')


def contract(*,expose):
    names=HOST+GEOMETRY if expose else HOST
    files={k:digest(HERE/k) for k in names}
    return dict(version=VERSION,modules=files,motion_authorized=False,automatic_recovery=False,
                host_journal='diagnostics.jsonl',response='diagnostic' if expose else None,
                scope='bound_summary' if expose else 'host_only',
                inspection='assessment.environment.inspection' if expose else None,
                registered_entry='registered_entry/2' if expose else None)


def snapshot(bindings):
    return {name:(HERE/name,sha) for name,sha in bindings['modules'].items()}


def budget_context(circuit,timing,skill,demo_s=None):
    """Read the *current* host accounting. Do not start, charge or reset a budget."""
    report=circuit.snapshot()
    cfg=report['config']
    used=report['by_skill'].get(skill,0)
    seconds=report['elapsed_wall_s']
    cost=cfg['weights'].get(skill,cfg['default_weight'])
    left=min(cfg['max_calls']-report['calls'],(cfg['max_cost']-report['cost'])//max(1,cost))
    if skill in cfg['per_skill']:
        left=min(left,cfg['per_skill'][skill]-used)
    # The independent demo clock is soft in this experiment. It cannot
    # grant planning time or extend the existing hard execution circuit.
    elapsed=sum(max(r['physics_s'],r['wall_s']) for r in timing)
    elapsed+=max(0.,seconds-sum(r['wall_s'] for r in timing))
    return dict(budget_current=bool(cfg['enabled'] and not report.get('stopped')),
                remaining_s=max(0.,cfg['max_wall_s']-seconds),remaining_calls=max(0,int(left)),
                elapsed_service_s=elapsed,remaining_demo_s=None if demo_s is None else demo_s-elapsed,
                no_video_limit=demo_s is None)


class SimulationLog:
    def __init__(self,binding,folder):
        self.contract=binding['diagnostic_harness']
        self.expose=self.contract['scope']=='bound_summary'
        if self.contract!=contract(expose=self.expose):
            raise ValueError('diagnostic version differs')
        history=[]
        if self.expose:
            table=json.loads((HERE/'recorded_tracking.json').read_bytes())
            if (table['schema']!='observed-tracking-context/1' or table['graph']!=binding['tracking_graph']
                    or table['motion_authorized'] is not False or table['policy_adjustment'] is not False):
                raise ValueError('invalid measured history source')
            history=table['examples']
        self.journal=Journal(binding['run'],binding['program'],binding['task'],history=history)
        self.path=folder/'diagnostics.jsonl'
        if self.path.exists():
            raise ValueError('diagnostics are single-session only')

    def _append(self,row):
        with self.path.open('a',encoding='utf8') as f:
            f.write(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')

    def observe(self,seq,name,args,reply,prior,now,wall_s,*,context=None):
        if self.journal.sequence+1!=seq or 'diagnostic' in reply:
            raise ValueError('diagnostic sequence or namespace conflict')
        row=self.journal.record(name,args,reply,prior,now,duration_s=wall_s,context=context)
        self._append(row)
        if self.expose:
            return dict(reply,diagnostic=self.journal.public(row))
        return reply

    def fault(self,name,args,prior):
        # Do not infer where a transport exception interrupted execution.
        # Do not copy any transport text or private credentials.
        row=self.journal.record(name,args,dict(status='execution_unknown',completed=False),
                                prior,prior)
        self._append(row)


def verify_log(folder,binding,tools):
    """Check one-to-one request correlation and immutable sidecar bindings offline."""
    import re
    package=binding['diagnostic_harness']
    if package.get('version')!=VERSION or package.get('motion_authorized') is not False:
        raise ValueError('unsupported diagnostic profile')
    if set(package['modules'])!=set(HOST+(GEOMETRY if package['response'] else ())):
        raise ValueError('incomplete module list')
    for name,sha in package['modules'].items():
        if not re.fullmatch(r'[a-z_]+\.(py|json)',name) or digest(folder/name)!=sha:
            raise ValueError('changed diagnostic source')
    path=folder/'diagnostics.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    if len(rows)!=len(tools):
        raise ValueError('response count differs')
    for seq,(t,row) in enumerate(zip(tools,rows),1):
        expected=hashlib.sha256(json.dumps(t['args'],sort_keys=True,separators=(',',':'),
                                     ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        if (row['session']!=binding['run'] or row['program']!=binding['program'] or row['task']!=binding['task']
                or row['version']!=VERSION or row['sequence']!=seq or row['tool']!=t['skill']
                or row['request_sha256']!=expected or row['motion_authorized'] is not False
                or row['disposition']['automatic_recovery'] is not False):
            raise ValueError('unbound diagnostic')
        if t['skill']=='preview_bimanual':
            from .diagnostics import effective_plan,identity
            out=t['output']
            plan=effective_plan(t['args'],out)
            if (row['plan_sha256']!=(identity(plan) if plan else None)
                    or row['preview']['feasible'] is not (out.get('assessment') or {}).get('feasible')):
                raise ValueError('original preview mismatch')
        if t['skill']=='move_bimanual' and row.get('matched_preview'):
            if (seq<2 or rows[seq-2]['sequence']!=row['matched_preview'] or
                    rows[seq-2]['tool']!='preview_bimanual' or rows[seq-2]['plan_sha256']!=expected or
                    rows[seq-2]['preview']['feasible'] is not True):
                raise ValueError('execution was not paired with this preflight')
    return len(rows)
