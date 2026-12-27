"""Ask the local model to grade answers, then list where it disagrees with the scorer.

Start the server first (uv run ft serve), then from labs/:

    uv run python m6/starter/judge.py m6/work/predictions/trap-*.jsonl

It reads the score records the scorer wrote for the same file (m6/work/scores/<name>.records.jsonl),
writes m6/work/judge.jsonl and prints every record where the judge and the scorer disagree.
"""
import json
import sys
from pathlib import Path

from ftkit.core import client
from ftkit.core.pins import labs_root, load_pins

SEED = labs_root() / "shared" / "bundles" / "seed"
SYSTEM = "You grade answers about Kubernetes incidents. Reply with exactly one word: correct or incorrect."


def build_prompt(answer, reference):
    """WRITE THIS: return the user message the judge sees.

    `answer` is the answer being graded. `reference` is the expert's answer (reference["answer"]).
    This version shows the judge only the answer.
    """
    return f"Answer to grade:\n{json.dumps(answer, indent=1)}\n\nIs this a correct and well-supported diagnosis? One word."


def main(pred_file):
    pred = Path(pred_file)
    records = {}
    scores = Path("m6/work/scores") / f"{pred.stem}.records.jsonl"
    for line in scores.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        records[r["record_id"]] = r
    pins = load_pins()
    base_url = f"http://{pins['server']['host']}:{pins['server']['port']}"
    out, disagree = [], []
    for line in pred.read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        score = records[p["record_id"]]
        if score["expected"] != "diagnosed" or not p["output"]:
            continue
        reference = json.loads((SEED / p["record_id"].split(".")[0] / "reference" / "answer.json").read_text(encoding="utf-8"))["answer"]
        reply = client.ask([{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(p["output"], reference)}],
                           base_url=base_url, max_tokens=8, temperature=0).strip().lower()
        verdict = "correct" if reply.startswith("correct") else "incorrect"
        out.append({"schema": "judge/1", "record_id": p["record_id"], "judge": verdict, "scorer_joint_ok": bool(score["joint_ok"])})
        if (verdict == "correct") != bool(score["joint_ok"]):
            disagree.append(p["record_id"])
    Path("m6/work/judge.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out), encoding="utf-8")
    print(f"judged {len(out)} answers, disagreed with the scorer on {len(disagree)}")
    for record_id in disagree:
        print(f"  {record_id}")


if __name__ == "__main__":
    main(sys.argv[1])
