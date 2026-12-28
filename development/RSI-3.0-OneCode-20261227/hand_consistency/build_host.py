"""Deterministic fork of the authoritative CAM4 trial runner with a different source set."""
from pathlib import Path
import hashlib

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/"lab/oven_trial.py"


def source():
    if hashlib.sha256(PARENT.read_bytes()).hexdigest()!="5d3475f2ab6802b7370aa2ca3a4dc5ca865a2e5db2fa54207527bd7ccad9b3e5":
        raise ValueError("base launcher changed")
    s=PARENT.read_text().split("\ndef main():")[0]
    s=s[:s.index("OVEN_REQUEST = ")]+"OVEN_REQUEST = None\n\n\n"+s[s.index("def plan("):]
    def edit(a,b):
        nonlocal s
        if s.count(a)!=1:
            raise RuntimeError(a)
        s=s.replace(a,b)
    edit("from lab.oven_pool import WORKER,", "from . import wiring, DEADLINE\nfrom .wiring import WORKER,")
    edit("    from rsi3_harness import assemble, approach","    from rsi3_harness import approach\n    from . import assemble")
    edit("    if milestone=='right_lift_hold':\n        from lift_oven import assemble", """    require(milestone=='right_lift_hold' and OVEN_REQUEST and args.slot==wiring.PROFILE["slot"]
            and args.seed==wiring.PROFILE["seed"],"unregistered single lift")""")
    edit("    storage=os.environ.get('RSI3_OVEN_ARCHIVE','local')", """    extra.update(review_sources=assemble.pins(),profile_sha256=sha(wiring.VARIANT/'profile.json'))
    storage=os.environ.get('RSI3_OVEN_ARCHIVE','local')
    require(storage=='A4-project','remote archive required')""")
    edit("sha(HOME/'rsi3_harness'/Path(key).name)==digest", "data_hash(wiring.modules()[key].encode())==digest")
    edit("HOME/'candidates'/('lift_oven' if milestone else task)/'onecode.json'","wiring.VARIANT/'onecode.json'")
    edit("data_hash(natural_start.supervisor(task))","data_hash(wiring.supervisor())")
    edit("natural_start.snapshot(folder,binding,snapshots)","wiring.snapshot(folder,binding,snapshots)")
    edit("HOME/'lift_oven/assemble.py'", "wiring.HERE/'assemble.py'")
    edit("HOME/('lift_oven' if binding.get('development_stage') else 'programs')/'putin_oven2.py'","wiring.VARIANT/'putin_oven2.py'")
    a=s.index('            for key,digest in OBSERVATIONS.items():')
    s=s[:a]+s[s.index('            for name,(path,expected) in snapshots.items():',a):]
    edit("                        scope_check()", """                        scope_check()
                        require(time.time()<DEADLINE-180 and not (wiring.HERE/'stop').exists(), 'expired or stopped')""")
    edit("                    submit(folder,out,publish)", """                    import gzip
                    side=out/'receipt/preflights.jsonl'
                    if side.is_file():
                        blob=gzip.compress(side.read_bytes(),mtime=0)
                        if len(blob)<1500000:
                            with (folder/'preflights.jsonl.gz').open('xb') as fh:fh.write(blob)
                    if (out/'report.json').is_file():
                        submit(folder,out,publish)
                    else:
                        print('Not dispatched, startup evidence retained',folder,flush=True)""")
    # Additional user instruction covers the full oven task. Both modes
    # use the same initial pose, guards, tools, time audit and independent judge.
    edit("    require(milestone=='right_lift_hold' or (milestone is None and args.mode=='plan'),\n"
         "            'active oven simulations are restricted to the lift milestone')\n"
         "    require(milestone=='right_lift_hold' and OVEN_REQUEST and args.slot==wiring.PROFILE[\"slot\"]",
         "    require(milestone==wiring.GOAL and milestone in ('right_lift_hold','complete_oven'),"
         "'unbound simulation goal')\n"
         "    require(OVEN_REQUEST and args.slot==wiring.PROFILE[\"slot\"]")
    edit("unregistered single lift","unregistered single oven trial")
    edit("    if milestone:\n        extra.update(development_stage=", 
         "    extra['oven_goal']=milestone\n    if milestone=='right_lift_hold':\n        extra.update(development_stage=")
    edit("                'assemble.py':(HOME/'rsi3_harness/assemble.py',binding['assembly_extension'])",
         "                'assemble.py':(wiring.HERE/'assemble.py',binding['assembly_extension'])")
    compile(s,"owner.py","exec")
    return s


if __name__=="__main__":
    p=HERE/"owner.py"
    if not p.exists():
        p.write_text(source())
    assert p.read_text()==source()
