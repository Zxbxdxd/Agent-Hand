"""Local index cross-check of the closed worker receipts, never a task judge."""
from pathlib import Path
import hashlib
import json
from .metrics import E,read,require,locate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    rows=[]
    for pin in sorted((E/"archive").glob("h??.json")):
        root=locate(pin.stem)
        m=read(pin)
        b=read(root/"binding.json")
        vault=read(root/"vault.json")["archive"]
        summary=read(root/"offline-audit.json")
        native=summary["native"]
        require(m["reverified"] and m["scope_closed"] and
                m["sha256"]==vault["sha256"] and vault["verified"] is True,"unsealed worker evidence")
        require(b["run"]==summary["run"]==root.name==vault["run"],"worker identity")
        require(b["gpu"]==7 and b["server"]=="A4" and b["simulation_only"] is True and
                b["attempts"]==1 and not any(b[k]for k in ("scene_truth","restore","robot_output",
                   "automatic_dispatch","model","model_api","frozen_validation")),"non-simulation binding")
        require(b["tracking_graph"]==native["graph"] and native["gains"]=="native_fp32",
                  "changed tracking stack")
        for group,prefix in (("observations",""),("review_sources","review-")):
            for filename,expected in b[group].items():
                p=root/(prefix+Path(filename).name)
                require(p.is_file() and not p.is_symlink() and digest(p)==expected,
                       f"unexpected {group} input {p}")
        require(digest(root/"review-profile.json")==b["profile_sha256"],"profile changed")
        rows.append(dict(tag=pin.stem,archive=vault["sha256"],program=b["program"],
             observer_files=len(b["observations"]),review_files=len(b["review_sources"]),
             tracking_graph=native["graph"],tool_contract=b["tool_contract"],
             history=native["submitted_history_equal"],references=native["body_references_equal"],
             trace=native["complete_trace"],motor_steps=native["motor_steps"],gains=native["gains"],
             closed_idle=summary["gpu_idle_on_close"],scope="A4 simulation",
             independent_accepted=summary["accepted"],timed=summary["timed_accepted"]))
    stats=dict(closed=len(rows),unique_archives=len({x["archive"]for x in rows}),
               graph_count=len({x["tracking_graph"]for x in rows}),
               tool_contracts=len({x["tool_contract"]for x in rows}),
               history_equal=sum(x["history"] is True for x in rows),
               body_reference_equal=sum(x["references"] is True for x in rows),
               complete_trace=sum(x["trace"] is True for x in rows),
               review_files=sum(x["review_files"] for x in rows),observer_files=sum(x["observer_files"] for x in rows),
               verified_profiles=len(rows),motor_steps=sum(x["motor_steps"] for x in rows))
    path=E/"checks/closed-integrity.json"
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(dict(summary=stats,runs=rows,scope="local sealed-file digests plus prior remote verification",
          promotion=False,task_decision=False),indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
    return stats


if __name__=="__main__":print(build())
