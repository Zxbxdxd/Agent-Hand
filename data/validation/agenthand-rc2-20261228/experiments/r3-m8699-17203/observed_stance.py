"""Single-frame evidence adjacent to the original sim25w preflight."""
import json
import numpy as np

from .stance_sweep_hint import stance_sweep_hint
from .worktop import observe_worktop


def surface(host, **args):
    # Only the explicitly requested tool can supply observed surface geometry.
    answer=host.support(**args)
    edge=observe_worktop(host,answer,**args)
    return dict(answer,worktop=edge)


def _plain(value):
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,np.ndarray):
        return value.tolist()
    raise TypeError('unsupported evidence field')


def clearance(host,q,reference):
    # Called after resolving the submitted gait but before the first packet.
    # The measured configuration is the SAME snapshot on both paths.
    # Compensated FK is deliberately disabled.
    from .record_stance import record
    record(host,q,reference)
    hint=stance_sweep_hint(host.workspace,host,q,reference)
    row=dict(frame_id=host.frame,empty=not bool(reference.held),hint=hint,
             historical_fk=False,original='not_returned')
    try:
        checked=host.workspace.check_stance(host,q,reference)
        row['original']='returned'
    except ValueError as exc:
        row.update(original='declined',message=str(exc))
        raise
    finally:
        # Trace refusals even when the upstream host immediately locks.
        with (host.out/'stance-hints.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,default=_plain,sort_keys=True,allow_nan=False)+'\n')
    return dict(checked,stance_sweep_hint=hint)
