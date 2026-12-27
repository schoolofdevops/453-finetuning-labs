"""Finds an incident bundle and renders its evidence as model input (contract section 5.2)."""
import json
import re
from pathlib import Path

from . import KitError


def find_bundle(id_or_path, seed_dir, extra=()):
    """A folder path is used as given; anything else is an ID under seed_dir, then under the validation folder
    that sits next to it (shared/bundles/val), then under each folder of `extra`."""
    as_path = Path(id_or_path)
    if as_path.is_dir():
        return as_path
    for folder in (Path(seed_dir), Path(seed_dir).parent / "val", *map(Path, extra)):
        by_id = folder / id_or_path
        if by_id.is_dir():
            return by_id
    raise KitError(f"no bundle {id_or_path!r}: not a folder, and not an ID under {seed_dir}")


def _id_order(item):
    digits = re.sub(r"\D", "", item["id"])
    return (int(digits) if digits else 0, item["id"])


def render(bundle_dir):
    """Return the evidence text. Reads only evidence/evidence.json and the files it lists.

    Truncation of long logs (contract section 5.2) is added by a later module. Redaction is done on the items,
    before `render_items` (see core/records.py).
    """
    evidence = Path(bundle_dir) / "evidence"
    try:
        index = json.loads((evidence / "evidence.json").read_text(encoding="utf-8"))
        items = sorted(index["items"], key=_id_order)
    except FileNotFoundError:
        raise KitError(f"no evidence/evidence.json in {bundle_dir}") from None
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise KitError(f"evidence/evidence.json in {bundle_dir} is not valid: {exc}") from None
    root = evidence.resolve()
    loaded = []
    for item in items:
        path = (evidence / item["path"]).resolve()
        if root not in path.parents:
            raise KitError(f"evidence item {item['id']} points outside the evidence folder: {item['path']}")
        try:
            body = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise KitError(f"evidence item {item['id']} lists {item['path']}, which does not exist") from None
        loaded.append({"id": item["id"], "kind": item["kind"], "captured_s": item["captured_s"], "text": body})
    return render_items(loaded)


def render_items(items):
    """The one function that turns evidence items into model input (contract section 5.2).

    Each item is a dict with id, kind, captured_s and text. Items are printed in ID order under a header line.
    """
    parts = []
    for item in sorted(items, key=_id_order):
        kind = item["kind"].replace("-", " ")
        parts.append(f"[{item['id']}] {kind} (captured at +{item['captured_s']}s)\n{item['text'].rstrip(chr(10))}")
    return "\n\n".join(parts)
