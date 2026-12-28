"""A4 loader for the immutable robot mesh subset. Never load a full scene."""
from pathlib import Path
from types import SimpleNamespace as NS
import json

import numpy as np

from rsi_agent_hand.hand import Hand

T = Path.cwd()
R = T / "runs"
BASE = T.parent / "onecode-mc23-chair24a"


def read(p):
    return json.loads(p.read_bytes())


def xmlmodel(robot, *, namespaced):
    if not namespaced:
        raise ValueError("expected a namespaced robot")
    with np.load(T/"robot-mesh-subset.npz", allow_pickle=False) as data:
        m = NS(**{name: data[name] for name in data.files})
    m.nmesh = len(m.mesh_vertadr)
    return m
