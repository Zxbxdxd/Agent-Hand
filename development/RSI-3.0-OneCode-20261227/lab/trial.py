"""Read-only excerpt from the RSI trial utilities for validating offline receipts."""
import hashlib
import json


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def data_hash(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return data_hash(path.read_bytes())


def read(path):
    return json.loads(path.read_bytes())
