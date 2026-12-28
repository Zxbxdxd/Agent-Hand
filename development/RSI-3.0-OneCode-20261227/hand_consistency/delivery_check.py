"""Read-only integration checks for local links, program pins and verdict counts."""
import json
from pathlib import Path
import re
from .metrics import E,T,read,require


def verify():
    out=E/"checks"
    report=read(out/"overview.json")
    inventory=read(out/"closed-integrity.json")
    current=sorted(x.stem for x in (E/"archive").glob("h??.json"))
    require(len(current)==len(set(current)) and report["simulations"]==len(current),"snapshot count")
    runs={r["slot"]:r for r in report["development_log"]}
    require(sorted(runs)==current and sorted(x["tag"] for x in inventory["runs"])==current,
            "mismatched trial indexes")
    require({p.name for p in (E/"experiments").iterdir()if p.is_dir()}==
            {v['run']for v in runs.values()},"unaccounted local run directory")
    for tag,row in runs.items():
        binding=read(E/"experiments"/row["run"]/"binding.json")
        plan=read(out/(tag+"-plan.json"))
        require(binding["program"]==plan["program"]==row["program"],"binding mismatch "+tag)
        require(0<plan["packet_bytes"]<131072,"wire budget")
        auth=read(E/"experiments"/row["run"]/"offline-audit.json")
        require(row['accepted']==bool(auth["accepted"]) and
            row["timed_accepted"]==bool(auth["timed_accepted"]),"changed acceptance")
    coverage=read(out/"terminal-coverage.json")
    require(len(coverage["requests"])==coverage["summary"]["last_stage_squeeze"],"terminal counter")
    sample=read(out/"paired-kinematics.json")
    require(report["rechecked"]==len(sample["pairs"]),"pair counter")
    apps=[]
    for path in (E/'RESULT.zh-CN.md',E/'STATUS.zh-CN.md',T/'hand_consistency/README.zh-CN.md'):
        refs=re.findall(r'\]\(([^)]+)\)',path.read_text())
        for item in refs:
            name=item.split("#")[0]
            require((path.parent/name).exists(),"unresolved path "+item)
        apps.append(dict(name=path.name,references=len(refs)))
    return dict(checked_trials=len(current),paired=len(sample["pairs"]),documents=apps)


if __name__=="__main__":print(json.dumps(verify(),ensure_ascii=False))
