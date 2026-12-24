"""Lossless cold storage for NEW independent scenes. Handles simulation assets only.

A slot consists of a pinned, registered MJB dictionary and a short stream of
literal and copy instructions. No object or robot values are patched at load
time. Access is read-only. Full bytes are checked before MuJoCo can read them.
"""
from contextlib import contextmanager
import hashlib
import json
import mmap
from pathlib import Path
import struct
import tempfile
import zlib

MAGIC=b'AHMJB1\x00\x00'
HEADER=struct.Struct('<8sQ32s32s')
RECORD=struct.Struct('<Iq')
CHUNK=65536
LIMIT=1024**3


def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def pack(source,basis,to):
    """For fixture construction only, never rewrite a model or prior archive."""
    size=source.stat().st_size
    if not 0<size<=LIMIT or not 0<basis.stat().st_size<=LIMIT:raise ValueError("model size")
    with source.open("rb") as f,basis.open("rb") as b,to.open("xb") as dest:
        dest.write(HEADER.pack(MAGIC,size,bytes.fromhex(hash_file(basis)),bytes.fromhex(hash_file(source))))
        with mmap.mmap(b.fileno(),0,access=mmap.ACCESS_READ) as ref:
            guess=0
            for raw in iter(lambda:f.read(CHUNK),b""):
                n=len(raw)
                start=guess
                if start<0 or ref[start:start+n]!=raw:
                    start=-1
                    # Match regions after an inserted mesh of different length.
                    for at in (0,n//2):
                        idx=ref.find(raw[at:at+80],max(0,guess+at-2**21),guess+at+2**21)
                        if idx>=at and ref[idx-at:idx-at+n]==raw:
                            start=idx-at
                            break
                if start<0:
                    literal=zlib.compress(raw,3)
                    dest.write(RECORD.pack(n,-len(literal)))
                    dest.write(literal)
                else:
                    dest.write(RECORD.pack(n,start))
                    guess=start
                guess+=n
    return to.stat().st_size


def decode(delta,basis,expected,destination=None):
    """Verify the full original SHA-256 even for a streamed smoke check."""
    with delta.open("rb") as src,basis.open("rb") as b:
        magic,length,pin,target=HEADER.unpack(src.read(HEADER.size))
        if (magic!=MAGIC or not 0<length<=LIMIT or hash_file(basis)!=pin.hex()
                or target.hex()!=expected):raise ValueError("asset binding")
        total=0
        h=hashlib.sha256()
        while total<length:
            n,offset=RECORD.unpack(src.read(RECORD.size))
            if n!=min(CHUNK,length-total):raise ValueError("record length")
            if offset>=0:
                if offset+n>basis.stat().st_size:raise ValueError("dictionary offset")
                b.seek(offset)
                block=b.read(n)
            else:
                if -offset>CHUNK+192:raise ValueError("literal length")
                z=zlib.decompressobj()
                block=z.decompress(src.read(-offset),max_length=n+1)
                if not z.eof or z.unused_data or z.unconsumed_tail:raise ValueError("literal stream")
            if len(block)!=n:raise ValueError("truncated model")
            h.update(block)
            if destination is not None:destination.write(block)
            total+=n
        if src.read(1) or h.hexdigest()!=expected:raise ValueError("wrong decoded model")
    return expected


def validate(directory,expected):
    raw=directory/"model.mjb"
    if raw.exists():
        if (directory/"model.delta").exists() or hash_file(raw)!=expected:raise ValueError("MJB identity")
        return expected
    return decode(directory/"model.delta",directory/"room.dictionary",expected)


@contextmanager
def materialize(directory,expected):
    if (directory/"model.mjb").exists():
        validate(directory,expected)
        yield directory/"model.mjb"
        return
    with tempfile.TemporaryDirectory(prefix='registered-mjb-') as transient:
        p=Path(transient)/"assembly.mjb"
        with p.open("xb") as f:decode(directory/"model.delta",directory/"room.dictionary",expected,f)
        if hash_file(p)!=expected:raise ValueError("temporary model digest")
        yield p


def load_model(directory,expected):
    import mujoco
    with materialize(directory,expected) as p:
        return mujoco.MjModel.from_binary_path(str(p))


def record_model(model,directory,output,expected):
    """References only after an independent save and byte comparison.

    A changed model has its own raw file. The actual bytes used are retained.
    This runs at initialization, with a fresh output directory for each trial.
    """
    import mujoco
    import shutil
    with tempfile.TemporaryDirectory(prefix='new-physical-scene-') as tmp:
        path=Path(tmp)/"initial.mjb"
        mujoco.mj_saveModel(model,str(path),None)
        pin=hash_file(path)
        if pin!=expected:
            with path.open("rb") as src,(output/"model.mjb").open("xb") as dest:
                shutil.copyfileobj(src,dest,1024*1024)
            if hash_file(output/"model.mjb")!=pin:raise ValueError("snapshot changed")
        else:validate(directory,expected)
        files={n:hash_file(directory/n) for n in ("model.mjb","model.delta","room.dictionary")
               if (directory/n).is_file()}
        with (output/"model-reference.json").open("x") as f:
            json.dump(dict(schema="registered-physics-bytes/1",sha256=pin,bytes=path.stat().st_size,
                       source_files=files,reference=pin==expected,scene=directory.name),f,sort_keys=True)
