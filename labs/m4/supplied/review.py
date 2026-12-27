"""Reviews one annotation against the recorded evidence, then shows the expert's explanation.

    uv run python m4/supplied/review.py m4/work/inc-0001.json        (from labs/)

Exit codes: 0 the verdict matches the reference and you cited evidence it also relies on;
1 a quotation is not in the evidence, a rule is not met, or your answer differs from the reference;
2 the review could not run (wrong folder, missing file, unknown bundle).

Nothing from reference/ or teaching/ is printed until every quotation is found and the rules are met.
"""
import json
import re
import sys
from pathlib import Path

from ftkit.core import KitError
from ftkit.core.schema import load_schema, validate


def squash(text):
    return re.sub(r"\s+", " ", text).strip()


def _read_json(path, what):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"no such file: {path}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise KitError(f"{what} {path} is not valid JSON: {exc}") from None


def _evidence_texts(bundle):
    index = _read_json(bundle / "evidence" / "evidence.json", "evidence index")
    return {item["id"]: (bundle / "evidence" / item["path"]).read_text(encoding="utf-8") for item in index["items"]}


def _rule_problem(annotation):
    if annotation["verdict"] == "insufficient-evidence" and not annotation["missing"].strip():
        return 'a verdict of "insufficient-evidence" needs a non-empty "missing": name the evidence you would need.'
    if annotation["verdict"] == "diagnosed" and not annotation["probable_cause"].strip():
        return 'a verdict of "diagnosed" needs a non-empty "probable_cause": say what you think went wrong.'
    return None


def review(path, root):
    root = Path(root)
    if not (root / "pyproject.toml").is_file() or not (root / "m4").is_dir():
        raise KitError("run this from the labs/ folder: cd labs")
    annotation = _read_json(path, "annotation")
    problems = validate(annotation, load_schema("annotation/1")) if isinstance(annotation, dict) else ["must be an object"]
    if problems:
        for problem in problems:
            print(problem)
        return 1
    bundle_id = annotation["bundle_id"]
    bundle = root / "shared" / "bundles" / "seed" / bundle_id
    if not bundle.is_dir():
        raise KitError(f"no recorded incident {bundle_id!r} in shared/bundles/seed")
    texts = {k: squash(v) for k, v in _evidence_texts(bundle).items()}
    failed = 0
    for entry in annotation["decisive"]:
        if entry["id"] not in texts or squash(entry["line"]) not in texts[entry["id"]]:
            failed += 1
            print(f"{entry['id']} does not contain: {entry['line']}")
            print(f"  Copy the line from: uv run ft bundle show {bundle_id} --item {entry['id']}")
    if failed:
        print(f"quotations: {failed} of {len(annotation['decisive'])} not found in the evidence")
        return 1
    rule = _rule_problem(annotation)
    if rule:
        print(rule)
        return 1
    ref = _read_json(bundle / "reference" / "answer.json", "reference")
    mine = [e["id"] for e in annotation["decisive"]]
    theirs = ref["decisive_ids"]
    relied_on = set(theirs) | set(ref["supporting_ids"])
    shared = sorted({i for i in mine if i in relied_on}, key=lambda s: int(s[1:]))
    verdict_ok = annotation["verdict"] == ref["answer"]["verdict"]
    print(f"your verdict: {annotation['verdict']}")
    print(f"reference verdict: {ref['answer']['verdict']}")
    print(f"you cited: {', '.join(dict.fromkeys(mine))}")
    print(f"the reference's decisive evidence: {', '.join(theirs)}")
    print(f"shared evidence: {', '.join(shared) if shared else 'none'}")
    print("Your wording of the symptom and the cause is not checked: compare it with the explanation yourself.")
    for title, name in (("the expert's explanation", "explanation.md"), ("plausible wrong answers", "wrong-answers.md")):
        print(f"--- {title} ---")
        print((bundle / "teaching" / name).read_text(encoding="utf-8").rstrip("\n"))
    if verdict_ok and shared:
        return 0
    differs = []
    if not verdict_ok:
        differs.append("your verdict differs from the reference")
    if not shared:
        differs.append("none of your cited evidence is evidence the reference relies on")
    print(f"{' and '.join(differs).capitalize()}. Read the explanation above and revise the annotation.")
    return 1


def main(argv=None, root=None):
    argv = sys.argv[1:] if argv is None else argv
    root = Path.cwd() if root is None else Path(root)
    if len(argv) != 1:
        print("usage: uv run python m4/supplied/review.py m4/work/inc-0001.json", file=sys.stderr)
        return 2
    try:
        return review(argv[0], root)
    except KitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
