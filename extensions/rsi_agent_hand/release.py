"""Deployment-owned provider selection and independent, content-pinned dependencies."""
import json
from pathlib import Path

from . import DEPLOYMENT
from .common import Rejection,canonical,file_hash, is_hash,require, seal

MANIFEST="skill-manifest.json"
SCHEMA="rsi-shared-skill-release/2"
PROVIDERS=("agent_hand","dexonomy")
BASELINE="0ea78b82f3ad1b398693a3619568f562ad9459cc07f5242ff374602a3526d340"
B_REQUIRED=("extensions/rsi_agent_hand/provider.py","extensions/rsi_agent_hand/hand.py",
            "extensions/rsi_revo2/model.py","extensions/rsi_revo2/control.py")
FORBIDDEN_FILES={"grasp_seeds.json","load_reference.py","candidates.json","remote_revo2_query.py",
                "synthesize_revo2.py","scene.npy","legacy.py","refit.npy","contact_squeeze_native.py"}
FORBIDDEN_SEGMENTS={"dexonomy","templates","synthesis","native-refinements","raw_anno","bilateral-left"}


def provider_name(config):
    """For new manifests only. V1 packages continue to use their original parser."""
    require(config.get("provider_schema")==DEPLOYMENT and config.get("grasp_provider") in PROVIDERS,
            "missing_or_unknown_grasp_provider","invalid_deployment")
    if config["grasp_provider"]=="agent_hand":
        require(not ({"synthesis","catalog_sha256","templates_directory","seed_candidates"} & set(config)),
                "foreign_grasp_dependency","invalid_deployment")
        require(config.get("synthesis_load_check","disabled")=="disabled",
                "offline_force_screen_not_supported","invalid_deployment")
    return config["grasp_provider"]


def make_provider(config, **kwargs):
    name=provider_name(config)
    if name=="agent_hand":
        from .provider import AgentHand
        return AgentHand(**kwargs)
    from .legacy import Legacy
    return Legacy(**kwargs)


def forbidden(path):
    p=Path(str(path).lower())
    return (bool(set(p.parts) & FORBIDDEN_SEGMENTS) or p.name in FORBIDDEN_FILES
            or str(p).endswith(("rsi_revo2/query.py","rsi_revo2/synthesis.py")))


def inventory(root, provider):
    """No skipped files, import caches or symlinks in a portable source tree."""
    root=Path(root)
    files={}
    for path in sorted(root.rglob("*")):
        key=path.relative_to(root).as_posix()
        require(not path.is_symlink(),"release_symlink","source_mismatch",path=key)
        if path.is_dir() or key==MANIFEST:continue
        require(path.is_file() and path.suffix not in (".pyc",".pyo"),
                "non_source_file","source_mismatch",path=key)
        require(provider!="agent_hand" or not forbidden(key),"old_solver_file","source_mismatch",path=key)
        files[key]=file_hash(path)
    if provider=="agent_hand":
        require(all(k in files for k in B_REQUIRED),"incomplete_agent_hand_source","source_mismatch")
    else:
        require(any(k.startswith("src/Dexonomy/dexonomy/") for k in files)
                and "extensions/rsi_agent_hand/legacy.py" in files,
                "incomplete_native_source","source_mismatch")
    return files


def package(source, config):
    p=provider_name(config)
    manifest={"schema":SCHEMA,"provider_schema":DEPLOYMENT,"grasp_provider":p,"base_release":BASELINE,
              "source_files":inventory(source,p)}
    seal(Path(source)/MANIFEST, canonical(manifest))
    return file_hash(Path(source)/MANIFEST)


def verify_source(source, pin, config):
    src=Path(source)
    provider=provider_name(config)
    try:
        require(is_hash(pin) and not (src/MANIFEST).is_symlink() and file_hash(src/MANIFEST)==pin,
                "release_pin","source_mismatch")
        manifest=json.loads((src/MANIFEST).read_bytes())
        require(manifest.get("schema")==SCHEMA and manifest.get("base_release")==BASELINE and
                provider_name(manifest)==provider,"manifest_provider","source_mismatch")
        actual=inventory(src,provider)
        require(actual==manifest["source_files"],"source_inventory","source_mismatch")
        return actual
    except Rejection:
        raise
    except (OSError,KeyError,ValueError) as exc:
        raise Rejection("source_mismatch","release_unreadable") from exc
