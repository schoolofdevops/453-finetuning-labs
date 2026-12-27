"""What a teacher model may and may not change when it rewords a reviewed answer.

It may change the words of the text fields. It may not bring in a name, a number or an evidence ID that is not in
the evidence or in the answer it was given. The check is by program, on identifier-looking words, and it is strict
on purpose: a flagged word is read by a person, who decides.
"""
import json
import re

IDENTIFIER = re.compile(r"[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)+|\b(?=[A-Za-z0-9_]*[A-Za-z])(?=[A-Za-z0-9_]*\d)[A-Za-z0-9_]+\b|\b\d{3,}\b")


def identifiers(text):
    """The words of a text that look like names, IDs or numbers: tracking-api, E3, TRACKING_DB_URL, 8081."""
    return set(IDENTIFIER.findall(text))


def _text(answer):
    return "\n".join([*[str(u) for u in answer.get("unknowns") or []], str(answer.get("next_check") or "")])


def wording_problems(original, reworded, evidence_text):
    """What a reworded answer changes that it may not: a list of sentences, empty when it is fine."""
    problems = []
    if not isinstance(reworded.get("unknowns"), list) or not isinstance(reworded.get("next_check"), str):
        return ["the reworded answer needs 'unknowns' (a list) and 'next_check' (text)"]
    if len(reworded["unknowns"]) != len(original.get("unknowns") or []):
        problems.append(f"unknowns: the list went from {len(original.get('unknowns') or [])} to {len(reworded['unknowns'])} entries")
    if not reworded["next_check"].strip():
        problems.append("next_check: is empty")
    known = identifiers(evidence_text) | identifiers(_text(original))
    for word in sorted(identifiers(_text(reworded)) - known):
        problems.append(f"{word} is not in the evidence or in the original answer: the rewording invented it")
    return problems


def parse_reply(text):
    """The JSON object in a model's reply, which may sit inside a code fence. Raises ValueError when there is none."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("the reply holds no JSON object")
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"the reply is not valid JSON ({exc.msg})") from None
    if not isinstance(value, dict) or not isinstance(value.get("unknowns"), list) or not isinstance(value.get("next_check"), str):
        raise ValueError("the reply needs 'unknowns' (a list) and 'next_check' (text)")
    return {"unknowns": [str(u) for u in value["unknowns"]], "next_check": value["next_check"]}
