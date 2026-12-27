"""Shows the evidence of an incident bundle and checks that a bundle folder is well formed.

Nothing here knows about a particular task: the rules are about files, IDs and quotations.
`summary` and `show_item` read only bundle.json and evidence/, so a learner cannot meet the answer by accident.
"""
import json
from pathlib import Path

from . import KitError
from .bundle import _id_order
from .schema import load_schema, validate

VERDICT = {"fault": "diagnosed", "healthy": "healthy", "insufficient-evidence": "insufficient-evidence"}


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"missing file: {path}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise KitError(f"{path} is not valid JSON: {exc}") from None


def _items(bundle_dir):
    """The evidence items in ID order, each with its text. Raises KitError for an unreadable bundle."""
    bundle_dir = Path(bundle_dir)
    evidence = bundle_dir / "evidence"
    index = _read_json(evidence / "evidence.json")
    try:
        entries = sorted(index["items"], key=_id_order)
        result = []
        for entry in entries:
            path = (evidence / entry["path"]).resolve()
            if evidence.resolve() not in path.parents:
                raise KitError(f"evidence item {entry['id']} points outside the evidence folder: {entry['path']}")
            try:
                text = path.read_text(encoding="utf-8")
            except FileNotFoundError:
                raise KitError(f"evidence item {entry['id']} lists {entry['path']}, which does not exist") from None
            result.append({"id": entry["id"], "kind": entry["kind"], "captured_s": entry["captured_s"], "text": text})
        return result
    except (KeyError, TypeError) as exc:
        raise KitError(f"evidence/evidence.json in {bundle_dir} is not valid: {exc}") from None


def _meta(bundle_dir):
    meta = _read_json(Path(bundle_dir) / "bundle.json")
    try:
        return meta["bundle_id"], meta["captured"]["tool"], meta["captured"]["points_s"]
    except (KeyError, TypeError) as exc:
        raise KitError(f"bundle.json in {bundle_dir} is not valid: {exc}") from None


def summary(bundle_dir):
    bundle_id, tool, points = _meta(bundle_dir)
    items = _items(bundle_dir)
    when = ", ".join(f"+{p}s" for p in points)
    lines = [f"bundle {bundle_id} (recorded on {tool}, captured at {when})"]
    kind_width = max((len(i["kind"]) for i in items), default=0)
    count_width = max((len(str(len(i["text"].splitlines()))) for i in items), default=1)
    for item in items:
        count = len(item["text"].splitlines())
        lines.append(f"{item['id']:<4}{item['kind']:<{kind_width}}  {count:>{count_width}} {'line' if count == 1 else 'lines'}")
    pick = next((i for i in items if i["kind"] == "logs"), items[0] if items else None)
    if pick:
        lines.append(f"show one item: uv run ft bundle show {bundle_id} --item {pick['id']}")
    return "\n".join(lines)


def show_item(bundle_dir, item_id):
    items = _items(bundle_dir)
    for item in items:
        if item["id"] == item_id:
            header = f"[{item['id']}] {item['kind'].replace('-', ' ')} (captured at +{item['captured_s']}s)"
            body = item["text"].splitlines()
            if not body:
                return f"{header}\n(this item is empty)"
            width = len(str(len(body)))
            return "\n".join([header] + [f"{n:>{width}}  {line}" for n, line in enumerate(body, 1)])
    known = ", ".join(i["id"] for i in items)
    raise KitError(f"no item {item_id!r} in this bundle; it has: {known}")


def bundle_dirs(path):
    """One bundle folder, or every bundle folder inside a folder, in name order. Skips *.partial."""
    path = Path(path)
    if not path.is_dir():
        raise KitError(f"not a folder: {path}")
    if (path / "bundle.json").is_file():
        return [path]
    found = sorted(p for p in path.iterdir() if p.is_dir() and not p.name.endswith(".partial") and (p / "bundle.json").is_file())
    if not found:
        raise KitError(f"no bundle found in {path}")
    return found


def _schema_problems(value, name, label):
    schema = load_schema(name)
    return [f"{label}: {p}" for p in validate(value, schema)]


def _load(path, label, problems):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        problems.append(f"{label} is missing")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        problems.append(f"{label} is not valid JSON: {exc}")
    return None


def validate_bundle(bundle_dir):
    """A list of plain-sentence problems; empty means the bundle is well formed."""
    bundle_dir = Path(bundle_dir)
    problems = []
    meta = _load(bundle_dir / "bundle.json", "bundle.json", problems)
    if isinstance(meta, dict):
        problems += _schema_problems(meta, "bundle/1", "bundle.json")
        if meta.get("case_type") != "fault":
            for key in ("family", "mechanism"):
                if meta.get(key) is not None:
                    problems.append(f"bundle.json: {key} must be null unless case_type is fault")
    index = _load(bundle_dir / "evidence" / "evidence.json", "evidence/evidence.json", problems)
    texts = {}
    if isinstance(index, dict):
        problems += _schema_problems(index, "evidence/1", "evidence/evidence.json")
        seen = set()
        root = (bundle_dir / "evidence").resolve()
        for entry in index.get("items", []) if isinstance(index.get("items"), list) else []:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not isinstance(entry.get("path"), str):
                continue
            if entry["id"] in seen:
                problems.append(f"evidence/evidence.json: {entry['id']} is listed more than once")
            seen.add(entry["id"])
            path = (bundle_dir / "evidence" / entry["path"]).resolve()
            if root not in path.parents:
                problems.append(f"{entry['id']} points outside the evidence folder: {entry['path']}")
            elif not path.is_file():
                problems.append(f"{entry['id']} lists {entry['path']}, which does not exist")
            else:
                texts[entry["id"]] = path.read_text(encoding="utf-8", errors="replace")
    ids = set(texts) | ({e["id"] for e in index["items"] if isinstance(e, dict) and "id" in e} if isinstance(index, dict) and isinstance(index.get("items"), list) else set())
    if (bundle_dir / "reference" / "answer.json").is_file() and isinstance(meta, dict):
        problems += _reference_problems(bundle_dir, meta, ids, texts)
    teaching = bundle_dir / "teaching"
    if teaching.is_dir():
        for name in ("explanation.md", "wrong-answers.md", "minimum-evidence.json"):
            if not (teaching / name).is_file():
                problems.append(f"teaching/{name} is missing")
        if (teaching / "minimum-evidence.json").is_file():
            minimum = _load(teaching / "minimum-evidence.json", "teaching/minimum-evidence.json", problems)
            if isinstance(minimum, dict):
                for eid in minimum.get("evidence_ids", []):
                    if eid not in ids:
                        problems.append(f"teaching/minimum-evidence.json cites {eid}, which is not in the bundle")
    return problems


def _reference_problems(bundle_dir, meta, ids, texts):
    problems = []
    ref = _load(bundle_dir / "reference" / "answer.json", "reference/answer.json", problems)
    if not isinstance(ref, dict):
        return problems
    schema_problems = _schema_problems(ref, "reference/1", "reference/answer.json")
    problems += schema_problems
    answer = ref.get("answer")
    if schema_problems or not isinstance(answer, dict):
        return problems
    want = VERDICT.get(meta.get("case_type"))
    if answer["verdict"] != want:
        problems.append(f"reference/answer.json: verdict {answer['verdict']} does not agree with case_type")
    if want == "diagnosed":
        if answer["cause_code"] != meta.get("mechanism"):
            problems.append("reference/answer.json: cause_code does not equal the mechanism in bundle.json")
        if not isinstance(answer["component"], dict):
            problems.append("reference/answer.json: a diagnosed answer needs a component")
    elif answer["cause_code"] is not None or answer["component"] is not None:
        problems.append("reference/answer.json: cause_code and component must be null")
    if want == "insufficient-evidence" and not answer["unknowns"]:
        problems.append("reference/answer.json: insufficient-evidence needs at least one unknown")
    cited = list(answer["evidence_ids"]) + list(ref["decisive_ids"]) + list(ref["supporting_ids"])
    for claim in ref["claims"]:
        for ev in claim["evidence"]:
            cited.append(ev["id"])
            if ev["id"] in texts and ev["contains"] not in texts[ev["id"]]:
                problems.append(f"{ev['id']} does not contain: {ev['contains']}")
    for eid in sorted(set(cited)):
        if eid not in ids:
            problems.append(f"reference/answer.json cites {eid}, which is not in the bundle")
    return problems


def review_status(bundle_dir):
    try:
        return json.loads((Path(bundle_dir) / "bundle.json").read_text(encoding="utf-8"))["review"]["status"]
    except (OSError, ValueError, KeyError, TypeError):
        return "unknown"


def item_count(bundle_dir):
    try:
        return len(json.loads((Path(bundle_dir) / "evidence" / "evidence.json").read_text(encoding="utf-8"))["items"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0
