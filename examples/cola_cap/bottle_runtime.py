"""Minimal physical asset adapter. No hand controller or privileged policy inputs.

Use one MjModel per concurrent rollout. Restore the small thread state together
with the normal MuJoCo checkpoint before evaluating dynamics or stepping again.
"""

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ASSET = Path(__file__).with_name("bottle.xml")
BREAK = math.radians(4)
RELEASE = 2.5 * math.pi
MIN_Z = 0.00888
THREAD = ("thread_x", "thread_y", "thread_tilt_x", "thread_tilt_y", "thread_z")


def _vec(xs, n):
    xs = tuple(map(float, xs))
    if len(xs) != n or not all(map(math.isfinite, xs)):
        raise ValueError(f"expected {n} finite coordinates")
    if n == 4 and abs(math.hypot(*xs) - 1) > 1e-5:
        raise ValueError("expected a unit quaternion in wxyz order")
    return " ".join(format(x, ".17g") for x in xs)


def add_bottle(root, pos, quat_wxyz=(1, 0, 0, 0), *, prefix="cola_", breakaway=0.120):
    """Insert only the floating bottle, 5 thread constraints and 33 neck pairs.

    root is an expanded MJCF Element before compilation. pos is the world
    position [m] of the bottom reference, NOT the bottle centre. Keeps the
    host table, solver, compiler, and external assets untouched. Rebuild any
    host keyframes, model hash bindings and initial-state arrays separately.
    """
    if root.tag != "mujoco" or len(root.findall("worldbody")) != 1:
        raise ValueError("one expanded MJCF worldbody required")
    if root.find(".//include") is not None:
        raise ValueError("expand includes before checking names")
    if root.find("keyframe/key") is not None:
        raise ValueError("remove and rebuild host keyframes with the new dimensions")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", prefix):
        raise ValueError("use a nonempty, unique ASCII prefix")
    if not math.isfinite(breakaway) or breakaway < 0.010:
        raise ValueError("breakaway must be finite and at least 0.010 N m")
    src = ET.parse(ASSET)
    bottle = src.find("worldbody/body[@name='bottle']")
    bottle.set("pos", _vec(pos, 3))
    bottle.set("quat", _vec(quat_wxyz, 4))
    bottle.find(".//joint[@name='cap_spin']").set("frictionloss", str(breakaway))
    parts = (bottle, src.find("equality"), src.find("contact"))
    existing = {x.get("name") for x in root.iter()}
    for part in parts:
        for node in part.iter():
            for field in ("name", "joint1", "joint2", "geom1", "geom2"):
                if field in node.attrib:
                    val = prefix + node.get(field)
                    if field == "name" and val in existing:
                        raise ValueError(f"duplicate scene name {val}")
                    node.set(field, val)
    root.find("worldbody").append(bottle)
    for section in parts[1:]:
        dst = root.find(section.tag)
        if dst is None:
            dst = ET.SubElement(root, section.tag)
        dst.extend(section)
    return bottle


class CapMechanics:
    """Passive loosening. Never sets qpos, qvel, ctrl or applied wrenches.

    Bind once to a newly compiled model, before advancing it. For the
    standalone XML use prefix="". For add_bottle use the same prefix as there.
    """

    def __init__(self, model, prefix="cola_", *, running=0.010):
        self.model = model
        spin = model.joint(prefix + "cap_spin")
        self.spin_q = int(spin.qposadr[0])
        self.spin_v = int(spin.dofadr[0])
        self.z_q = int(model.joint(prefix + "cap_z").qposadr[0])
        self.ids = [model.equality(prefix + name).id for name in THREAD]
        self.breakaway = float(model.dof_frictionloss[self.spin_v])
        self.running = float(running)
        if not (0 < self.running <= self.breakaway < math.inf):
            raise ValueError("bind before a rollout, require 0 < running <= breakaway")
        self._stage = "closed"

    @property
    def stage(self):
        return self._stage

    def _apply(self, data, stage):
        loss = {"closed": self.breakaway, "loose": self.running, "free": 0.0}[stage]
        self.model.dof_frictionloss[self.spin_v] = loss
        data.eq_active[self.ids] = int(stage != "free")
        self._stage = stage

    def reset(self, data):
        """Call immediately after mj_resetData for a fresh closed bottle."""
        self._apply(data, "closed")

    def capture(self):
        return {
            "stage": self.stage,
            "breakaway": self.breakaway,
            "running": self.running,
        }

    def restore(self, data, checkpoint):
        """After restoring MjData, before mj_forward. No pose-based relatching."""
        if (
            checkpoint.get("stage") not in ("closed", "loose", "free")
            or checkpoint.get("breakaway") != self.breakaway
            or checkpoint.get("running") != self.running
        ):
            raise ValueError("invalid or incompatible thread checkpoint")
        self._apply(data, checkpoint["stage"])

    def before_step(self, data):
        """Call immediately before EVERY mj_step. Events are for audit only."""
        if self.stage == "free":
            return ()
        angle = data.qpos[self.spin_q]
        events = ()
        if self.stage == "closed" and angle >= BREAK:
            self._apply(data, "loose")
            events = ("break",)
        if angle >= RELEASE and data.qpos[self.z_q] >= MIN_Z:
            self._apply(data, "free")
            events += ("disengage",)
        return events
