"""Reuse the unique class mask already checked by native boxed localization, on request.

No class-only pose or synthesized pixels. The original selected mask, identity,
mesh, camera and optical depth remain mandatory. Re-read at placement.
"""

import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np

from .common import digest, is_hash, require

KEY = "support_sampling"
MODE = "verified_class"
INDEX = "verified_surface_masks_v1"
TOKEN = "_surface_review_record"
MISMATCH = "source_mismatch"
INSUFFICIENT = "observation_insufficient"
ERRORS = (
    KeyError,
    TypeError,
    ValueError,
    OSError,
    IndexError,
    AttributeError,
    EOFError,
    OverflowError,
)


def requested(args):
    if KEY not in args:
        return False
    require(type(args[KEY]) is str and args[KEY] == MODE, "unexpected_support_sampling")
    return True


def fields():
    return {
        "type": "string",
        "enum": [MODE],
        "description": "Use only the single verified same-frame SAM3 class mask to fit the support plane. Requires a successful boxed SAM3/WAPR registration. No fallback. Repeat this option in support_review and re-preview any changed target.",
    }


def _rectangle(m):
    y, x = np.nonzero(m)
    require(len(x) > 0, "empty_support_mask", INSUFFICIENT)
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], int)


def agreement(boxed, classes, identity):
    from rsi_vision.identity import class_instance

    require(
        isinstance(boxed, np.ndarray)
        and isinstance(classes, np.ndarray)
        and boxed.ndim == 2
        and classes.shape == (1, *boxed.shape)
        and boxed.dtype == classes.dtype == np.bool_
        and 64 <= boxed.size <= 4_000_000,
        "one_class_instance_required",
        INSUFFICIENT,
    )
    require(
        type(identity.get("class_instance_index")) is int
        and identity["class_instance_index"] == 0
        and class_instance(boxed, classes) == 0,
        "class_identity_changed",
        MISMATCH,
    )
    require(
        hashlib.sha256(boxed.tobytes()).hexdigest() == identity["mask_sha256"],
        "box_mask_changed",
        MISMATCH,
    )
    full = classes[0]
    inside = int(np.count_nonzero(full & boxed))
    count = int(boxed.sum())
    total = int(full.sum())
    box, reference = (_rectangle(m) for m in (boxed, full))
    a = np.maximum(box[:2], reference[:2])
    b = np.minimum(box[2:], reference[2:])
    inter = int(np.prod(np.maximum(b - a, 0)))
    union = int(
        np.prod(box[2:] - box[:2]) + np.prod(reference[2:] - reference[:2]) - inter
    )
    require(
        count >= 64
        and total >= 64
        and inside * 100 >= count * 95
        and inter * 100 >= union * 90,
        "instance_outline_disagreement",
        INSUFFICIENT,
    )
    return {
        "box_pixels": count,
        "class_pixels": total,
        "overlap": inside,
        "outline_iou": inter / union,
        "boxed_containment": inside / count,
    }


def _read(session, key):
    from rsi_vision.identity import verified_pose

    obj = session.visual_objects[key]
    oid, fid = obj["observation_id"], obj["frame_id"]
    identity = obj["identity"]
    require(
        verified_pose(obj, key, oid)
        and obj["source"] == "sam3_wapr_rgbd"
        and all(
            isinstance(v, str) and re.fullmatch("[0-9a-f]{32}", v) for v in (oid, fid)
        ),
        "registered_support_required",
        MISMATCH,
    )
    frame = session.visual_frames[fid]
    now = float(session.data.time)
    require(
        frame["time_s"] == obj["time_s"] == now
        and session.visual_status.get("frame_id") == fid
        and key not in (getattr(session, "disturbed_visual_objects", {}) or {}),
        "support_frame_expired",
        "stale_observation",
    )
    prompt = session.vision_config["objects"][key]["prompt"]
    require(
        prompt == identity["registered_prompt"] == identity["prompt"],
        "label_conflict",
        MISMATCH,
    )
    root = Path(session.output).resolve() / "vision"
    pose, exposure = root / oid, root / fid
    source = Path(frame["class_mask_sources"][prompt])
    job = source.parent
    require(
        not root.is_symlink()
        and source.name == "class_segmentation"
        and job.parent == root
        and re.fullmatch("[0-9a-f]{32}", job.name)
        and not job.is_symlink()
        and Path(frame["directory"]).resolve() == exposure
        and Path(obj["artifact_directory"]).resolve() == pose,
        "surface_frame_path",
        MISMATCH,
    )
    pins = {}

    def blob(folder, file):
        path = folder / file
        require(
            path.is_file()
            and path == path.resolve()
            and path.stat().st_size <= 32 * 2**20,
            "surface_source_changed",
            MISMATCH,
        )
        raw = path.read_bytes()
        pins[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        return raw

    def metadata(folder, file):
        return json.loads(blob(folder, file))

    for folder in {pose, job}:
        q = metadata(folder, "request.json")
        require(
            q["frame_id"] == fid
            and q["object_id"] == key
            and q["mode"] == "pose"
            and q["prompt"] == q["registered_prompt"] == prompt
            and "box_xyxy_px" in q,
            "different_localization",
            MISMATCH,
        )
    require(
        metadata(source, "request.json") == {"prompt": prompt},
        "class_prompt_changed",
        MISMATCH,
    )
    for filename in ("rgb.png", "depth.npy", "camera.json"):
        raw = blob(exposure, filename)
        require(
            all(blob(path, filename) == raw for path in {pose, job}),
            "frame_input_changed",
            MISMATCH,
        )
        if filename == "rgb.png":
            require(blob(source, filename) == raw, "class_image_changed", MISMATCH)
    blob(exposure, "robot_depth_matches.npy")
    boxinfo = metadata(pose, "sam3.json")
    clsinfo = metadata(source, "sam3.json")
    require(
        boxinfo["status"] == clsinfo["status"] == "segmented"
        and boxinfo["source"] == clsinfo["source"] == "sam3_native"
        and is_hash(clsinfo["checkpoint_sha256"])
        and boxinfo["checkpoint_sha256"] == clsinfo["checkpoint_sha256"]
        and clsinfo["count"] == boxinfo["count"] == 1
        and identity["instance_index"] == 0,
        "ambiguous_or_unmatched_segmentation",
        INSUFFICIENT,
    )
    original = blob(source, "masks.npy")
    if job != pose:
        require(
            original == blob(pose, "class_masks.npy"), "class_copy_changed", MISMATCH
        )
    cls = np.load(io.BytesIO(original), allow_pickle=False)
    box = np.load(io.BytesIO(blob(pose, "selected_mask.npy")), allow_pickle=False)
    stats = agreement(box, cls, identity)
    cam = metadata(exposure, "camera.json")
    require(
        cam["time_s"] == now and box.shape == (cam["height"], cam["width"]),
        "surface_camera_changed",
        MISMATCH,
    )
    proof = {
        "schema": "same-frame-surface/1",
        "observation_id": oid,
        "frame_id": fid,
        "class_observation": job.name,
        "mask_sha256": hashlib.sha256(cls[0].tobytes()).hexdigest(),
        "identity_sha256": digest(identity),
        "files_sha256": digest(pins),
        "sampling": MODE,
        "mask_pixels_synthesized": 0,
        **stats,
    }
    return cls[0], proof, frame


def register(session, result):
    """Seal when a localization succeeds. Failing to seal removes only this optional choice."""
    key = result.get("object_id")
    if not (
        result.get("status") == "localized"
        and result.get("completed") is True
        and key
        and key != getattr(session, "manipulation_id", None)
    ):
        return
    try:
        _, proof, frame = _read(session, key)
        require(
            proof["observation_id"] == result.get("observation_id")
            and proof["frame_id"] == result.get("frame_id"),
            "wrong_mask_binding",
            MISMATCH,
        )
        frame.setdefault(INDEX, {})[proof["observation_id"]] = digest(proof)
        result["surface_sampling_available"] = MODE
    except ERRORS:
        result["surface_sampling_available"] = None


def sample(session, key):
    mask, proof, frame = _read(session, key)
    require(
        frame.get(INDEX, {}).get(proof["observation_id"]) == digest(proof),
        "unsealed_or_changed_support_mask",
        MISMATCH,
    )
    return mask, proof


def recheck(session, record):
    from .support_query import query

    req = record["request"]
    result = query(session, req)
    require(
        result.get("completed")
        and result.get("evidence_sha256") == record["estimate_sha256"],
        "changed_support_evidence",
        "stale_preview",
        next_skill="preview_held_placement",
    )
