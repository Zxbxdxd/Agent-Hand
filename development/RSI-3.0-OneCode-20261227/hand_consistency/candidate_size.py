"""Compression and module identity checks only, with no plan or admission operation."""
from pathlib import Path
import json,hashlib,base64,lzma
from .metrics import E,read,locate,require
from .candidate_rank import update


def unique(text,old,new):
    require(text.count(old)==1,"unknown module revision")
    return text.replace(old,new)


def package(bundle):
    order=sorted(bundle,key=lambda name:(name.replace("approach_v2","entry_geometry"),name))
    data=json.dumps({k:bundle[k]for k in order},separators=(",",":"),ensure_ascii=True).encode()
    require(len(data)<=512*1024,"decompression ceiling")
    p=lzma.compress(data,filters=[dict(id=lzma.FILTER_LZMA2,dict_size=512*1024,preset=6)])
    require(lzma.decompress(p,memlimit=8*1024*1024)==data,"altered observer")
    return len(base64.b64encode(p))


def source():
    base=locate("h99")
    prior=read(base/"binding.json")
    original={k:(base/Path(k).name).read_text()for k in prior["observations"]}
    for k,v in original.items():
        require(hashlib.sha256(v.encode()).hexdigest()==prior["observations"][k],"pinned file")
    module=Path(__file__).with_name("digit_screen.py").read_text()
    test=update(dict(original),module,unique)
    for k,v in test.items():compile(v,k,"exec")
    return original,test


def build():
    raw,current=source()
    original=package(raw);repacked=package(current)
    baseline=read(E/"checks/h99-plan.json")["packet_bytes"]
    # Leave > 500 B for the three new provenance hashes in local metadata.
    estimate=baseline-original+repacked+512
    result=dict(reference="h99",changed=sorted(k for k in raw if raw[k]!=current[k]),
         previous_b64=original,candidate_b64=repacked,estimated_wire_with_reserve=estimate,
         estimate_within_limit=estimate<131072,modules_compiled=len(current),
         new_module_sha256=hashlib.sha256(current["rsi_oven2/free_sweep_rank.py"].encode()).hexdigest(),
         actually_dispatched=False,nonbinding=True,device_memory_limit=8388608,measured_motion=False)
    require(result["estimate_within_limit"],"estimated packet limit")
    (E/"checks/observer-size.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":print(build())
