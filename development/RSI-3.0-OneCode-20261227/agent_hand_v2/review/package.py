"""Make a compact, source-plus-evidence handoff. Does not install, sign or change any selector."""
from __future__ import annotations
from difflib import unified_diff
import hashlib
import json
import os
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from ..common import check, fingerprint
from .. import VERSION, REVISION
from .baseline import ROOT, T, V, audit, read, relative
from .delivery import verify
from .results import D, readback

NAME = "AgentHand-V2-RC1-20261227"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def files():
    yield ROOT/"exports"/(NAME+".html")
    for p in sorted(V.rglob("*")):
        if p.is_file():
            check(p.suffix in (".py", ".md", ".json", ".in", ".html") and p.resolve() == p, "unexpected_source", path=str(p))
            yield p
    for s in ("REQUIREMENTS", "IMPLEMENTATION"):
        yield T/("AGENT_HAND_V2_"+s+".zh-CN.md")
    for n in ("baseline.json", "readback.json", "results.json", "history.json", "solver.json", "arms.json",
              "door.json", "revisions.json", "benchmark.json", "interface-tests.log", "harness-tests.log",
              "fresh.json", "reach.json", "routes.json", "depth.json", "posture.json", "withdraw.json",
              "wrist.json", "batch.json", "v2-revisions.json", "origins.json", "anchor.json", "remote-cleanup.json",
              "cleanup-m8203.json", "legacy-signatures.json", "metrology-plan.json", "window-plan.json", "prelaunch-m8201.zip"):
        yield D/n
    for folder in (D/"hand-v2-encoders-20261227", D/"hand-v2-terminal-window-20261227",
                   D/"simulation/r3-m8202-17203", D/"simulation/r3-m8203-17203"):
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                check(p.resolve() == p and p.suffix in (".py",".gz",".zip",".json",".log",".jsonl"),
                      "unexpected_evidence", path=str(p))
                yield p


def entry_patch():
    path = "scripts/rsi_pinned_storage.py"
    before = (D/"before/rsi_pinned_storage.py").read_text().splitlines(True)
    after = (ROOT/path).read_text().splitlines(True)
    patch = "".join(unified_diff(before,after,"a/"+path,"b/"+path))
    check('["hand", "v2"]' in patch and patch.count("@@") == 2, "shared_source_changed")
    return patch.encode()


def package():
    verify()
    evidence = readback()
    check(evidence == read(D/"results.json"), "unconfirmed_evidence")
    check(audit() == read(D/"readback.json")["baseline"], "baseline_drift")
    for name in ("interface-tests.log", "harness-tests.log"):
        check((D/name).read_text().strip().endswith("OK"), "tests_not_complete")
    patch = entry_patch()
    (D/"entry.patch").write_bytes(patch)
    chosen = list(files())+[D/"entry.patch"]
    manifest = dict(schema=VERSION, release=REVISION, candidate_only=True, requires_existing_rsi_workspace=True,
                    external_models_bundled=False, robot_output=False, selector_changed=False,
                    entry_sha256=fingerprint(ROOT/"scripts/rsi_pinned_storage.py"),
                    baseline_entry_sha256=fingerprint(D/"before/rsi_pinned_storage.py"),
                    launcher_sha256=fingerprint(ROOT/"scripts/rsi_experiment.py"),
                    files={relative(p): fingerprint(p) for p in chosen})
    check(len(chosen)==len(manifest["files"]), "duplicated_source")
    content = (json.dumps(manifest,sort_keys=True,ensure_ascii=False,indent=2)+"\n").encode()
    (D/"release.json").write_bytes(content)
    out = ROOT/"exports"/(NAME+".zip")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        from pathlib import Path
        path = Path(tmp)/out.name
        with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
            z.writestr("README.zh-CN.md", """# AgentHand V2 RC1

先打开 [本地验收页](exports/AgentHand-V2-RC1-20261227.html)，或从 [交付说明](development/RSI-3.0-OneCode-20261227/AGENT_HAND_V2_IMPLEMENTATION.zh-CN.md) 开始。
[接入手册](development/RSI-3.0-OneCode-20261227/agent_hand_v2/README.zh-CN.md) 和
[文件摘要](data/validation/agenthand-v2-20261227/release.json) 一起核对。
本包保留工作区相对路径，需要原 RSI 3.0 环境和受控的 B74 资产。没有真实硬件或实验授权。
不从压缩包直接运行程序。仅在独立开发副本中审阅入口差异和新源码，不覆盖已签名的控制程序。
""")
            z.writestr(relative(D/"release.json"), content)
            for p in chosen:
                z.write(p,relative(p))
        with ZipFile(path) as z:
            check(z.testzip() is None and len(z.namelist()) == len(chosen)+2, "archive_verification")
            for key, expected in manifest["files"].items():
                check(sha(z.read(key)) == expected, "archive_content_changed", path=key)
        check(path.stat().st_size <= 12*2**20 and not out.is_symlink(), "archive_size_or_path")
        os.replace(path,out)
    pin = fingerprint(out)
    out.with_suffix(".zip.sha256").write_text(pin+"  "+out.name+"\n")
    return dict(path=relative(out), files=len(manifest["files"]), bytes=out.stat().st_size, sha256=pin)


if __name__ == "__main__":
    print(json.dumps(package()))
