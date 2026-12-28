"""Check one closed trial before retiring its disposable GPU cache and duplicate input frames."""
import json
from pathlib import Path
import subprocess
from .audit import locate, review
from .transport import E
from lab.oven_vault import check_remote
from lab.trial import read,sha,require
from rsi_chair_mobile.launch import SSH

REMOVE = r'''
from pathlib import Path
import json, tarfile, hashlib, os, fcntl, shutil

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for q in iter(lambda:f.read(1<<20),b""):h.update(q)
    return h.hexdigest()

root=Path("/shared/zxb-1/runtime/rsi-code/checks")
top=root/d["pool"]
job=top/"jobs"/d["run"]
archive=root/"rsi3-oven-evidence-20261227"/(d["run"]+".tar.gz")
if (not __debug__ or top.resolve()!=top or job.resolve()!=job or archive.resolve()!=archive or
        not top.parent==root or job.parent!=top/"jobs" or not top.name.startswith("onecode-mc23-r3m86")):
    raise ValueError("out-of-scope receipt")
with (top/"stop").open("rb") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert (top/"stop").is_file() and not (top/"ready.json").exists() and not (top/"vision.sock").exists()
    assert not (top/"stop").is_symlink() and list((top/"jobs").iterdir())==[job]
    assert sha(archive)==d["sha256"] and sha(job/"receipt/closed.json")==d["closed"]
    assert sha(top/"sources/sim25w/release.json")==d["release"]
    with tarfile.open(archive) as src:
        def doc(k):
            return json.load(src.extractfile(k))
        binding=doc("binding.json")
        assert binding["pool"]==top.name and binding["run"]==job.name and binding["program"]==d["program"]
        assert doc("scope-closed.json")["scoped_authorizations"][0]["enabled"] is False
        report=doc("job/report.json")
        assert report["worker_exit_code"]==0 and report["reconciliation"]==doc("job/terminal-audit.json")
        assert report["reconciliation"]["status"]=="RECONCILED"
        assert len(src.getmembers())==d["files"]
        frames=job/"frames"
        cache=top/"cache"
        assert not any(path.is_symlink() for t in (frames,cache) for path in (t,*t.rglob("*")))
        def match(x):
            ref=job/"receipt"/x.relative_to(job)
            return (ref.is_file() and ref.resolve()==ref and
                    sha(x)==sha(ref)==hashlib.sha256(src.extractfile(
                       'job/receipt/'+str(x.relative_to(job))).read()).hexdigest())
        copies=[x for x in frames.rglob("*") if x.is_file()]
        assert copies and all(match(x) for x in copies)
        sizes={t.name:sum(x.stat().st_size for x in t.rglob("*") if x.is_file()) for t in (cache,frames)}
    assert shutil.rmtree.avoids_symlink_attacks
    assert not (top/"ready.json").exists() and not (top/"vision.sock").exists()
    shutil.rmtree(cache)
    shutil.rmtree(frames)
    print(json.dumps(dict(d,removed_bytes=sizes,duplicate_frames=len(copies),scope_closed=True,
                reverified=True,retained="receipts,original source,model,commands,logs,full vault")))
'''


def finish(tag):
    folder=locate(tag)
    path=E/"archive"/(tag+".json")
    validation=review(tag)
    binding=read(folder/"binding.json")
    require(not validation["activation"] and validation["program"]==binding["program"],"open session")
    check_remote(folder)
    if path.exists():
        require(read(path)["sha256"]==validation["archive"]["sha256"],"changed archive")
        return read(path)
    a=validation["archive"]
    ids=dict(run=folder.name,pool=binding["pool"],release=binding["release_sha"],program=binding["program"],
             closed=a["closed"],sha256=a["sha256"],files=a["count"])
    proc=subprocess.check_output([*SSH,'cd /shared/zxb-1/runtime/rsi-code/checks && exec python3 -ISB -'],
                 input=("d="+repr(ids)+"\n"+REMOVE).encode(),timeout=100)
    answer=json.loads(proc)
    require(answer["reverified"] and answer["sha256"]==a["sha256"],"bad response")
    with path.open("xb") as f:f.write(proc)
    return answer

DIAGNOSTIC = r"""
from pathlib import Path
import hashlib, tarfile, json
p=Path("/shared/zxb-1/runtime/rsi-code/checks/rsi3-oven-evidence-20261227")/(ident["run"]+".tar.gz")
assert p.resolve()==p and __debug__
h=hashlib.sha256()
with p.open("rb") as f:
    for chunk in iter(lambda:f.read(2**20),b""):h.update(chunk)
assert h.hexdigest()==ident["pin"]
result={}
with tarfile.open(p) as src:
    for name,pin in ident["entries"].items():
        path="job/receipt/"+name
        m=src.getmember(path)
        assert m.isfile() and m.size<=2**20
        raw=src.extractfile(m).read()
        assert hashlib.sha256(raw).hexdigest()==pin
        result[name]=[json.loads(line) for line in raw.splitlines()]
print(json.dumps(dict(ident,logs=result),allow_nan=False))
"""


def decisions(tag):
    folder=locate(tag)
    path=E/"checks"/(tag+"-decisions.json")
    original=review(tag)
    require(original["activation"] is False and 0<len(original["program"]),"open")
    items=read(folder/"vault.json")["files"]
    allow=("palm-routes.jsonl","route-gaps.jsonl","reach-catalog.jsonl","state-bindings.jsonl",
           "sweep-certificate.jsonl","visibility-study.jsonl","orientation.jsonl","target-support.jsonl","nominal-stance.jsonl","unsent-stance.jsonl")
    entries={k:items["job/receipt/"+k] for k in allow if "job/receipt/"+k in items}
    ident=dict(run=folder.name,pin=original["archive"]["sha256"],entries=entries)
    if not entries:
        return {}
    if path.is_file():
        data=read(path)
    else:
        request=("ident="+repr(ident)+"\n"+DIAGNOSTIC).encode()
        r=subprocess.check_output([*SSH,"cd /shared/zxb-1/runtime/rsi-code/checks && exec python3 -ISB -"],
                                   input=request,timeout=65)
        data=json.loads(r)
        require(len(r)<2**20 and all(data[k]==v for k,v in ident.items()),"bad diagnostic")
        with path.open("xb") as f:f.write(r)
    require(all(data[k]==v for k,v in ident.items()),"diagnostic disconnected")
    return data["logs"]
