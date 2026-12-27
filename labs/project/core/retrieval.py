"""Retrieval over a folder of documents: passages, a SQLite FTS5 index ranked by BM25, a leak check (module 10).

Generic: no task knowledge. Standard library only (`sqlite3`). The query is built by the caller from the evidence;
nothing here reads a reference answer except `leak_problems`, which reads it only to make sure it is NOT in the corpus.
"""
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from . import KitError

MIN_PASSAGE = 200      # a piece of a page shorter than this is a stub, not a passage
MIN_LINE = 40          # a line shorter than this is too generic to count as a copy
MAX_TERMS = 40
STOP = frozenset("the and for are but not you all can had her was one our out has have this that with from they will "
                 "would there their what about which when your were been into than then them these those some such "
                 "pod pods".split())
SKIP = {"ATTRIBUTION.md", "README.md"}  # about the corpus, not part of it
FRONT = re.compile(r"\A---\n.*?\n---\n", re.S)
SHORTCODE = re.compile(r"^\s*\{\{[<%].*?[>%]\}\}\s*$", re.M)
HEADING_CODE = re.compile(r'\{\{[<%]\s*heading "([^"]+)"\s*[>%]\}\}')
WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}")


def passages(docs_dir):
    """Every passage of every .md file under docs_dir, in file name then page order. Ids are `<stem>#<n>`."""
    found = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        if path.name in SKIP:
            continue
        text = SHORTCODE.sub("", FRONT.sub("", path.read_text(encoding="utf-8")))
        text = HEADING_CODE.sub(r"\1", text)
        number = 0
        for part in re.split(r"\n(?=#{1,3} )", text):
            part = part.strip()
            if len(part) < MIN_PASSAGE:
                continue
            number += 1
            first = part.splitlines()[0]
            heading = re.sub(r"\s*\{#[^}]*\}\s*$", "", first.lstrip("# ").strip()) if first.startswith("#") else path.stem
            found.append({"id": f"{path.stem}#{number}", "doc": path.name, "heading": heading, "text": part})
    if not found:
        raise KitError(f"no document found in {docs_dir}: expected .md files")
    return found


def _hash(items):
    digest = hashlib.sha256()
    for p in sorted(items, key=lambda p: p["id"]):
        digest.update(f"{p['id']}\n{p['text']}\n".encode("utf-8"))
    return digest.hexdigest()


def build_index(items, out):
    """Write the FTS5 table to `out` (replacing an earlier file). Returns {"passages": n, "sha256": hash of the text}."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    try:
        db = sqlite3.connect(out)
        db.execute("CREATE VIRTUAL TABLE p USING fts5(id UNINDEXED, doc UNINDEXED, heading, body, tokenize='porter unicode61')")
    except sqlite3.OperationalError as exc:
        raise KitError(f"this Python's SQLite has no FTS5 ({exc}). Use the Python that uv installs: uv run python") from None
    with db:
        db.executemany("INSERT INTO p VALUES (?,?,?,?)", [(p["id"], p["doc"], p["heading"], p["text"]) for p in items])
    db.close()
    return {"passages": len(items), "sha256": _hash(items)}


def index_sha256(index):
    """The hash of the text held in a built index (the same value `build_index` returns)."""
    if not Path(index).is_file():
        raise KitError(f"no index at {index}: build it first with `ft index build`")
    db = sqlite3.connect(index)
    try:
        rows = db.execute("SELECT id, body FROM p").fetchall()
    except sqlite3.DatabaseError as exc:
        raise KitError(f"{index} is not a usable index: {exc}") from None
    finally:
        db.close()
    return _hash([{"id": r[0], "text": r[1]} for r in rows])


def terms(query):
    """Distinct words of the query, most frequent first (then alphabetical), at most MAX_TERMS, stop words dropped."""
    counts = Counter(w.lower() for w in WORD.findall(query))
    ranked = sorted((w for w in counts if w not in STOP), key=lambda w: (-counts[w], w))
    return ranked[:MAX_TERMS]


def search(index, query, k=3):
    """The k best passages by BM25, best first: a list of {id, doc, heading, text, score}. Equal scores sort by id."""
    if not Path(index).is_file():
        raise KitError(f"no index at {index}: build it first with `ft index build`")
    words = terms(query)
    if not words:
        return []
    match = " OR ".join(f'"{w}"' for w in words)
    db = sqlite3.connect(index)
    try:
        rows = db.execute("SELECT id, doc, heading, body, bm25(p, 0.0, 0.0, 2.0, 1.0) AS s FROM p WHERE p MATCH ? "
                          "ORDER BY s, id LIMIT ?", (match, k)).fetchall()
    except sqlite3.DatabaseError as exc:
        raise KitError(f"{index} is not a usable index: {exc}") from None
    finally:
        db.close()
    return [{"id": r[0], "doc": r[1], "heading": r[2], "text": r[3], "score": round(r[4], 2)} for r in rows]


def format_passages(hits, max_chars):
    """The block that goes in the prompt: a header line per passage, then its text cut to max_chars."""
    parts = []
    for h in hits:
        text = h["text"] if len(h["text"]) <= max_chars else h["text"][:max_chars - 1].rstrip() + "…"
        parts.append(f"[{h['id']}] {h['doc']}: {h['heading']}\n{text}")
    return "\n\n".join(parts)


def whole_query(items):
    """Every word of the evidence. The naive query: the lesson shows why it retrieves noise."""
    return "\n".join(i["text"] for i in items)


def error_query(items, patterns):
    """Only the lines that match one of the patterns (regular expressions)."""
    rules = [re.compile(p) for p in patterns]
    return "\n".join(line for i in items for line in i["text"].splitlines() if any(r.search(line) for r in rules))


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _protected(bundle_roots):
    ids, lines, answers = set(), {}, set()
    for root in bundle_roots:
        for folder in sorted(Path(root).glob("*/bundle.json")):
            base = folder.parent
            meta = json.loads(folder.read_text(encoding="utf-8"))
            ids.update(v for v in (meta.get("bundle_id"), meta.get("blueprint_id")) if v)
            for f in sorted((base / "evidence").glob("*")):
                if f.name != "evidence.json" and f.is_file():
                    for line in f.read_text(encoding="utf-8").splitlines():
                        if len(line.strip()) >= MIN_LINE:
                            lines.setdefault(line.strip(), {})[meta.get("blueprint_id") or base.name] = meta.get("bundle_id", base.name)
            ref = base / "reference" / "answer.json"
            if ref.is_file():
                for s in _strings(json.loads(ref.read_text(encoding="utf-8"))):
                    if len(s) >= MIN_LINE or re.fullmatch(r"[a-z]+(-[a-z]+)*\.[a-z]+(-[a-z]+)*", s):
                        answers.add(s)
    return ids, lines, answers


def leak_problems(items, bundle_roots):
    """Sentences naming every passage that holds an incident id, a blueprint id, an evidence line or a reference answer."""
    ids, lines, answers = _protected(bundle_roots)
    found = []
    for p in items:
        text = p["text"]
        for i in sorted(ids):
            if re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", text):
                found.append(f"passage {p['id']} names the recorded incident or blueprint {i}")
        for line, owners in lines.items():
            if len(owners) == 1 and line in text:  # a line every blueprint shares is generic kubectl layout, not an answer
                found.append(f"passage {p['id']} holds an evidence line of {next(iter(owners.values()))}: {line[:60]}")
                break
        for a in sorted(answers):
            if a in text:
                found.append(f"passage {p['id']} holds reference answer text: {a[:60]}")
    return found
