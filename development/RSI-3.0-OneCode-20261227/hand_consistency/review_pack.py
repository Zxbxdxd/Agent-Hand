"""Create a local, content-verified review archive, with no deployment or raw camera data."""
from pathlib import Path
from io import BytesIO
import json,hashlib,tarfile
from .metrics import E,T,read,require
from .delivery_check import verify

BASE=E.parents[2]
HERE=Path(__file__).resolve().parent
DEST=E/"AgentHand-oven-review.tar.xz"


def selection():
    selected={E/"RESULT.zh-CN.md",E/"STATUS.zh-CN.md",E/"index.html",T/"agent_hand_v2/synthesis.py"}
    for mask in ("*.py","*.html","*.js","*.md","tests/*.py","variants/h??/profile.json","variants/h??/putin_oven2.py"):
        selected.update(HERE.glob(mask))
    for mask in ("archive/h??.json","releases/*.json","checks/unit-tests.log","checks/rc1-regression.log",
                 "checks/base-regression.log","checks/*.json","experiments/*/offline-audit.json",
                 "experiments/*/binding.json","experiments/*/vault.json","experiments/*/review-profile.json"):
        for p in E.glob(mask):
            if not p.stat().st_size:continue
            if p.suffix==".json":
                try:read(p)
                except json.JSONDecodeError:continue
            selected.add(p)
    # The example observer set supports no-motion source and compression review.
    example=E/"experiments"/"r3-m8699-17203"
    for filename in read(example/"binding.json")["observations"]:
        selected.add(example/Path(filename).name)
    for p in selected:
        require(p.is_file() and not p.is_symlink() and p.resolve()==p and p.is_relative_to(BASE),"unexpected member")
    return sorted(selected,key=lambda x:x.relative_to(BASE).as_posix())


def build():
    checks=verify()
    paths=selection()
    note="""# AgentHand V2 微波炉联调审阅副本

从 data/validation/agenthand-rc2-20261228/RESULT.zh-CN.md 开始，或用浏览器打开同目录的 index.html。完整过程见 STATUS.zh-CN.md。开发说明与测试在 development/RSI-3.0-OneCode-20261227/hand_consistency 下。

这是本地审阅副本。没有发布、派发、真机控制或重启权限。程序编号包括未派发的候选，实际仿真次数以独立归档索引为准。包内提供候选源码、观测器样例、测试日志、逐轮验收与 A4 索引。完整工作区依赖、相机帧、模型权重和整程轨迹未重复打包。原始证据保存在各轮 vault.json 指向的项目归档。不要将此目录直接覆盖到主线。

可在解包目录使用 sha256sum -c SHA256SUMS 核对内容。
"""
    temp=DEST.with_suffix(".part")
    records={}
    with tarfile.open(temp,mode="w:xz",preset=3) as archive:
        def put(name,data):
            require(name not in records,"duplicate archive entry")
            entry=tarfile.TarInfo(name=name)
            entry.mode=0o644
            entry.size=len(data)
            archive.addfile(entry,BytesIO(data))
            records[name]=hashlib.sha256(data).hexdigest()
        put("README.zh-CN.md",note.encode())
        for p in paths:put(p.relative_to(BASE).as_posix(),p.read_bytes())
        put("SHA256SUMS","".join(f"{digest}  {name}\n"for name,digest in sorted(records.items())).encode())
    with tarfile.open(temp,"r|xz") as archive:
        seen=set()
        for item in archive:
            require(item.isfile() and item.name not in seen and not Path(item.name).is_absolute()
                  and ".."not in Path(item.name).parts,"invalid member")
            seen.add(item.name)
            digest=hashlib.sha256(archive.extractfile(item).read()).hexdigest()
            require(digest==records[item.name],"review file changed")
        require(set(records)==seen,"incomplete archive")
    temp.replace(DEST)
    checksum=hashlib.sha256(DEST.read_bytes()).hexdigest()
    DEST.with_suffix(".xz.sha256").write_text(checksum+"  "+DEST.name+"\n")
    return dict(**checks,archive=str(DEST),members=len(records),bytes=DEST.stat().st_size,sha256=checksum)


if __name__=="__main__":print(json.dumps(build(),ensure_ascii=False))
