"""Build the official hand with six actuators and explicit URDF mimic constraints."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ACTIVE_SUFFIXES = ("thumb_metacarpal", "thumb_proximal", "index_proximal",
                   "middle_proximal", "ring_proximal", "pinky_proximal")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class HandProfile:
    def __init__(self, document):
        self.document = document
        self.side = document["side"]
        self.active = document["active_joints"]
        self.joints = document["joints"]
        # Native Revo2 qpos is serialized in hand.xml order. Deployment manifests
        # sort dictionary keys and must never permute the eleven finger joints.
        native = [f"{self.side}_{finger}_{link}_joint"
                  for finger in ("thumb", "index", "middle", "ring", "pinky")
                  for link in (("metacarpal", "proximal", "distal") if finger == "thumb"
                               else ("proximal", "distal"))]
        self.names = native if set(native) == set(self.joints) else list(self.joints)
        if self.side not in ("left", "right") or len(self.active) != 6:
            raise ValueError("Expected a six-actuator Revo2 hand")
        self.mapping = np.zeros((len(self.names), 6))
        self.offset = np.zeros(len(self.names))
        for row, name in enumerate(self.names):
            spec = self.joints[name]
            if name in self.active:
                self.mapping[row, self.active.index(name)] = 1
            else:
                mimic = spec["mimic"]
                self.mapping[row, self.active.index(mimic["joint"])] = mimic["multiplier"]
                self.offset[row] = mimic["offset"]
        # Account for follower limits, rather than clipping after expanding.
        self.lower = np.array([self.joints[n]["lower"] for n in self.active])
        self.upper = np.array([self.joints[n]["upper"] for n in self.active])
        self.speed = np.array([self.joints[n]["velocity"] for n in self.active])
        self.effort = np.array([self.joints[n]["effort"] for n in self.active])
        for row, name in enumerate(self.names):
            col = int(np.flatnonzero(self.mapping[row])[0])
            scale = self.mapping[row, col]
            lo, hi = sorted((np.array([self.joints[name]["lower"], self.joints[name]["upper"]])
                             - self.offset[row]) / scale)
            self.lower[col] = max(self.lower[col], lo)
            self.upper[col] = min(self.upper[col], hi)
            self.speed[col] = min(self.speed[col], self.joints[name]["velocity"] / abs(scale))
        if np.any(self.lower > self.upper):
            raise ValueError("Inconsistent mimic limits")

    def vector(self, targets):
        if not isinstance(targets, dict) or set(targets) != set(self.active):
            raise ValueError("Provide all six active joint names, no passive joints")
        u = np.array([targets[n] for n in self.active], dtype=float)
        if u.shape != (6,) or not np.isfinite(u).all():
            raise ValueError("Non-finite hand targets")
        if np.any(u < self.lower) or np.any(u > self.upper):
            raise ValueError("Hand target outside coupled joint limits")
        return u

    def expand(self, u):
        return self.mapping @ np.asarray(u) + self.offset

    def active_torque(self, full_torque):
        """Virtual-work mapping for q_full = M u + b. Never actuate followers."""
        result = self.mapping.T @ np.asarray(full_torque)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite mapped torque")
        return result


def build_hand(vendor, output, side):
    vendor, output = Path(vendor).resolve(), Path(output).resolve()
    if side not in ("left", "right"):
        raise ValueError("Unknown hand side")
    output.mkdir(parents=True, exist_ok=False)
    urdf = vendor / f"revo2_system/urdf/revo2_{side}.urdf"
    converter = vendor / "urdf_to_mjcf.py"
    module_spec = importlib.util.spec_from_file_location("brainco_converter", converter)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    xml_path = output / f"{side}.xml"
    tree = module.build_mjcf(module.UrdfModel(urdf), xml_path, "urdf")
    root = tree.getroot()
    tree.write(output / "official-unactuated.xml", encoding="utf-8", xml_declaration=True)
    root.find("option").set("timestep", ".0025")
    root.find("option").set("integrator", "implicitfast")
    root.find("compiler").set("fusestatic", "false")
    active = [f"{side}_{suffix}_joint" for suffix in ACTIVE_SUFFIXES]
    joints = {}
    urdf_root = ET.parse(urdf).getroot()
    for joint in urdf_root.findall("joint"):
        if joint.get("type") == "fixed":
            continue
        limit = joint.find("limit")
        value = {k: float(limit.get(k)) for k in ("lower", "upper", "effort", "velocity")}
        mimic = joint.find("mimic")
        if mimic is not None:
            value["mimic"] = {"joint": mimic.get("joint"),
                              "multiplier": float(mimic.get("multiplier", "1")),
                              "offset": float(mimic.get("offset", "0"))}
        joints[joint.get("name")] = value
    assets = {"urdf": file_hash(urdf), "converter": file_hash(converter)}
    for mesh in root.findall("asset/mesh"):
        path = (output / mesh.get("file")).resolve()
        assets[str(path.relative_to(vendor))] = file_hash(path)
    document = {"schema": "revo2-hand/1", "side": side, "active_joints": active,
                "joints": joints, "source_files": assets,
                "vendor_commit": subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip(),
                "controller": {"kind": "bounded_position_pd", "kp": 5.0, "kv": .04,
                               "physics_hz": 400, "armature": .001, "joint_damping": .03},
                "coupling_model": "official_urdf_linear_mimic; not hardware-calibrated",
                "effort_source": "official_urdf; not calibrated from marketing grip force",
                "palm_site": f"{side}_palm", "tcp_site": f"{side}_grasp_center",
                "tcp_in_hand_m": [0., 0., .09], "base_body": f"{side}_hand_base_link",
                "body_groups": {f: [b.get("name") for b in root.findall(".//body")
                                     if b.get("name", "").startswith(f"{side}_{f}_")]
                                for f in ("thumb", "index", "middle", "ring", "pinky")}}
    profile = HandProfile(document)
    # MuJoCo's automatic parent filter does not exclude a fixed root welded to
    # world. Explicitly reproduce adjacent-link filtering for the standalone
    # bench as well as the subsequently attached hand. Nonadjacent links remain
    # collision enabled. Do not discard actual finger/object contacts.
    contacts = ET.SubElement(root, "contact")
    document["adjacent_collision_exclusions"] = []
    for joint in urdf_root.findall("joint"):
        parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
        if parent == "world":
            continue
        ET.SubElement(contacts, "exclude", body1=parent, body2=child)
        document["adjacent_collision_exclusions"].append([parent, child])
    for joint in root.findall(".//body/joint"):
        joint.set("damping", ".03")
        joint.set("armature", ".001")
    equality = ET.SubElement(root, "equality")
    for name, spec in joints.items():
        if "mimic" in spec:
            mimic = spec["mimic"]
            ET.SubElement(equality, "joint", name=name+"_coupling", joint1=name,
                          joint2=mimic["joint"], polycoef=f'{mimic["offset"]} {mimic["multiplier"]} 0 0 0',
                          solref="0.005 1")
    actuator = ET.SubElement(root, "actuator")
    for i, name in enumerate(active):
        ET.SubElement(actuator, "position", name=name, joint=name, kp="5", kv="0.04",
                      ctrlrange=f"{profile.lower[i]} {profile.upper[i]}",
                      forcerange=f"{-profile.effort[i]} {profile.effort[i]}")
    base = root.find(f".//body[@name='{side}_hand_base_link']")
    ET.SubElement(base, "site", name=document["palm_site"], pos="0 0 .06", size=".003", rgba="0 1 0 1")
    ET.SubElement(base, "site", name=document["tcp_site"], pos="0 0 .09", size=".003", rgba="1 0 0 1")
    for finger in document["body_groups"]:
        tip = root.find(f".//body[@name='{side}_{finger}_tip_link']")
        if tip is not None:
            ET.SubElement(tip, "site", name=f"{side}_{finger}_tip", size=".002", rgba="0 0 1 1")
    ET.indent(tree)
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)
    document["model_sha256"] = file_hash(xml_path)
    document["profile_sha256"] = digest(document)
    (output / "profile.json").write_text(json.dumps(document, indent=2)+"\n")
    return document
