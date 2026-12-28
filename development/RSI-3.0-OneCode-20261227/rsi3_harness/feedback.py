"""Simulation feedback boundary. No foot measurements, estimator or contact-derived readiness."""
from __future__ import annotations

import ast
import hashlib
import math
from numbers import Real
from pathlib import Path

VERSION='kinematic-feedback/1'
ROBOT=('time_s','base_T','q_rad','dq_rad_s','hands','control_phase','kinematic_ready')
HAND=('fk','wrist_fk','encoder_rad','command_rad')
STATUS=('physical_state_unknown','error','stop_run','physical_lock','stop_reason','stopped_reason',
        'protection_triggered','execution_conflict','locked','fault','control_status','lease_lost',
        'emergency_stop','transport_lost','disconnected','stopped','state_version')
FORBIDDEN=frozenset(['sole_loads','foot_force','foot_forces','pressure','foot_wrench','foot_wrenches',
                     'sole_force','foot_pressure','ground_reaction','load_cells','stationary_ready',
                     'mj_contactForce','loaded_soles','sensordata','cfrc_ext','efc_force','qfrc_constraint',
                     'support_effort','SupportEffort','foot_load','foot_loads','sole_load','sole_pressure',
                     'ground_reaction_force','foot_force_estimate','ground_contact_force','load_ready',
                     'left_foot_force','right_foot_force','foot_contact_ready','cop_measured'])
CONTROLS=('rsi_sim2real/native_plant.py','rsi_sim2real/metatron_walk.py',
          'rsi_sim2real/metatron_runtime.py','rsi_sim2real/minimal.py',
          'rsi_sim2real/tracking.py','rsi_sim2real/direct_pose.py','rsi_sim2real/compact_approach.py',
          'rsi_sim2real/free_arm_arrival.py')


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def contract():
    return dict(version=VERSION,foot_force_feedback=False,foot_force_estimation=False,
                pressure_admission=False,force_derived_readiness=False,
                source_sha256=digest(__file__),robot_fields=list(ROBOT),hand_fields=list(HAND),
                force_fields_required=[],independent_scoring='original_environment_only')


def source_guard(code):
    rejected=set()
    for token in ast.walk(ast.parse(code)):
        value=None
        if isinstance(token,ast.Name):
            value=token.id
        elif isinstance(token,ast.Attribute):
            value=token.attr
            if (value=='loads' and isinstance(token.value,(ast.Name,ast.Attribute)) and
                    getattr(token.value,'id',getattr(token.value,'attr',None)) in ('judge','soles','feet','foot')):
                rejected.add('force-derived loads')
        elif isinstance(token,ast.Constant) and isinstance(token.value,str):
            value=token.value
        elif isinstance(token,ast.ImportFrom) and token.module:
            value=token.module.rsplit('.',1)[-1]
        if value in FORBIDDEN:
            rejected.add(value)
    if rejected:
        raise ValueError('force-dependent input: '+str(sorted(rejected)))


def check_sources(source,release,task,code):
    """Fail closed on a changed native chain. No simulator or judge is imported."""
    paths=list(CONTROLS)
    if task in ('chair_push','chair_approach_grip'):
        paths+=['rsi_chair_push/feedback.py','rsi_chair_push/transport.py','rsi_chair_push/unloaded_clearance.py',
                'rsi_chair_push/balanced_ready.py','rsi_cola/walk.py','planted_host.py']
    result={}
    source_guard(code)
    for name in paths:
        path=source/name
        if digest(path)!=release['files'][name]:
            raise ValueError('unverified control dependency '+name)
        source_guard(path.read_text())
        result[name]=digest(path)
    return result


def require_fields(state,keys):
    if not isinstance(state,dict) or any(k not in state for k in keys):
        raise ValueError('incomplete kinematic state')


def observation(obs):
    """Project only the body/hand fields. Never touch unrelated safety or task evidence."""
    require_fields(obs,('robot','vision','task'))
    robot=obs['robot']
    require_fields(robot,('base_T','q_rad','dq_rad_s','hands'))
    h=robot['hands']
    require_fields(h,('left','right'))
    clean={k:robot[k] for k in ROBOT+STATUS if k in robot}
    clean['hands']={}
    for side in ('left','right'):
        require_fields(h[side],HAND)
        clean['hands'][side]={k:h[side][k] for k in HAND+STATUS if k in h[side]}
    if 'kinematic_ready' in clean:
        clean['kinematic_ready']=clean['kinematic_ready'] is True and kinematic_ready(clean)
    out=_project({k:x for k,x in obs.items() if k not in ('loads','robot')})
    out['robot']=clean
    return out


def _project(value):
    # Keep the task's hand/object contact_intent.loads. It lists requested
    # manipulation loads (such as gravity), never a foot sensor.
    if isinstance(value,dict):
        return {k:_project(v) for k,v in value.items() if k not in FORBIDDEN}
    if isinstance(value,list):
        return [_project(x) for x in value]
    return value


def reply(result,obs):
    row=_project({k:v for k,v in result.items() if k not in ('loads','observation')})
    if 'observation' in result:
        row['observation']=obs
    return row


def evidence(obs):
    robot=obs['robot']
    fields=set(robot)
    for h in robot['hands'].values():
        fields.update(h)
    return dict(policy=VERSION,robot=sorted(robot),hands={s:sorted(h) for s,h in robot['hands'].items()},
                foot_channels=sorted(fields&(FORBIDDEN-{'stationary_ready','load_ready'})),
                force_derived_flags=sorted(fields&{'stationary_ready','load_ready'}))


def kinematic_ready(robot):
    # Both posture and rates are required. No evidence of a reaction
    # force is produced or inferred from this test.
    try:
        q=robot['q_rad']
        rates=robot['dq_rad_s']
        base=robot['base_T']
        if (len(q)!=29 or len(rates)!=29 or len(base)!=4 or any(len(row)!=4 for row in base)
                or not all(isinstance(v,Real) and not isinstance(v,bool) and math.isfinite(v)
                           for v in [*q,*rates,*(n for row in base for n in row)])):
            return False
        if any(abs(a-b)>1.e-6 for a,b in zip(base[3],(0.,0.,0.,1.))):
            return False
        x,y,z=[row[:3] for row in base[:3]]
        cross=[x[(i+1)%3]*y[(i+2)%3]-x[(i+2)%3]*y[(i+1)%3] for i in range(3)]
        return bool(all(abs(sum(t*t for t in row)-1.)<.002 for row in (x,y,z))
                    and abs(sum(a*b for a,b in zip(x,y)))<.002
                    and all(abs(a-b)<.002 for a,b in zip(z,cross))
                    and max(map(abs,rates))<=.20 and z[2]>math.cos(math.radians(20.)))
    except (KeyError,ValueError,TypeError,IndexError,OverflowError):
        return False
