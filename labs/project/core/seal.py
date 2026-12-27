"""The sealed test set's checksum (contract sections 1.4, 12.1).

This code records the checksum the school published and can hash an archive's bytes to compare. It never extracts
an archive: only `ft test open`, in module 15, will.
"""
import hashlib
import json
import re
from pathlib import Path

from . import KitError


def read_checksum(path):
    """Return (dataset, sha256, archive file name) from a file named test-<dataset>.sha256."""
    path = Path(path)
    match = re.fullmatch(r"test-([a-z0-9][a-z0-9-]*)\.sha256", path.name)
    if not match:
        raise KitError(f"{path.name}: the checksum file must be named test-<dataset>.sha256")
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise KitError(f"no checksum file: {path}") from None
    parts = text.split()
    if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
        raise KitError(f"{path} must hold one line: 64 hexadecimal characters, two spaces and the archive's file name")
    return match.group(1), parts[0], parts[1]


def _hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(checksum_file, *, archive=None, record=None):
    """Return the sealed/1 record. With an archive, hash its bytes and refuse a mismatch."""
    dataset, digest, name = read_checksum(checksum_file)
    verified = None
    if archive is not None:
        archive = Path(archive)
        if not archive.is_file():
            raise KitError(f"no such archive: {archive}")
        if _hash_file(archive) != digest:
            raise KitError(f"{archive} does not match the recorded checksum for {dataset}. Fetch the archive again")
        verified = True
    doc = {"schema": "sealed/1", "dataset": dataset, "sha256": digest, "archive": name, "opened": False, "verified": verified}
    if record is not None:
        record = Path(record)
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def refuse_open():
    raise KitError("the test set stays sealed until module 15: nothing reads it before then")
