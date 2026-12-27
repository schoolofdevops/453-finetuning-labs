"""Makes the practice set for module 8: m8/supplied/records-flawed.jsonl.

Only twelve incidents have been recorded, one for each blueprint, so a lesson about duplicates and a leaking split has
nothing to work on. This script builds a practice set from the twelve, with the same result every time (the seed is 453):

  12 records  the twelve recorded incidents, built by the kit
   6 records  recaptures of five of them: the same incident seen again, so the ages, times, Pod name suffixes,
              addresses and random IDs differ and nothing else does (the planted duplicates)
  12 records  one renamed variant of each incident: the service and namespace names changed, so the text is different
              but the scenario is the same (these are not duplicates; they must stay with their blueprint)
   1 record   an answer that names a cause the cited evidence does not show (the planted unsupported answer)

The split is made by record, which divides blueprints: the leak that the lab repairs. It is a practice set made from
twelve recordings, not the course's training set.

Run from labs/:   uv run python m8/supplied/make-practice.py [--out FILE]
"""
import argparse
import json
import random
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ftkit.core import dataset
from ftkit.core.bundlecheck import bundle_dirs
from ftkit.core.records import build, load_bundle, task_builder, to_line

SEED = 453
TASK = "k8s-rca"
SEED_DIR = Path("shared/bundles/seed")
ALPHABET = "bcdfghjklmnpqrstvwxz2456789"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# bundle number -> the IDs of its recaptures
RECAPTURES = {1: ["inc-1001", "inc-1101"], 3: ["inc-1003"], 5: ["inc-1005"], 7: ["inc-1007"], 9: ["inc-1009"]}
RENAMES = [("quayside", "wharfside"), ("tracking-api", "manifest-api"), ("tracking_api", "manifest_api"), ("TRACKING", "MANIFEST"),
           ("tracking", "manifest"), ("label-printer", "label-writer"), ("label_printer", "label_writer"), ("LABEL_PRINTER", "LABEL_WRITER")]


class Volatile:
    """Changes what changes between two captures of one incident, and nothing else."""

    def __init__(self, rng):
        self.rng = rng
        self.hashes, self.suffixes, self.ips, self.uids = {}, {}, {}, {}
        self.shift = rng.randint(3600, 3 * 86400)

    def word(self, length):
        letters = [self.rng.choice(ALPHABET) for _ in range(length)]
        if not any(c.isdigit() for c in letters):
            letters[self.rng.randrange(length)] = self.rng.choice("2456789")
        return "".join(letters)

    def hash(self, old):
        if old not in self.hashes:
            self.hashes[old] = self.word(len(old))
        return self.hashes[old]

    def suffix(self, old):
        if old not in self.suffixes:
            self.suffixes[old] = self.word(len(old))
        return self.suffixes[old]

    def when(self, y, mo, d, h, mi, s):
        return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s)) + timedelta(seconds=self.shift)

    def age(self, text):
        match = re.fullmatch(r"(\d+)([smh])(?:(\d+)s)?", text)
        seconds = int(match.group(1)) * {"s": 1, "m": 60, "h": 3600}[match.group(2)] + int(match.group(3) or 0)
        seconds = max(1, seconds + self.rng.randint(-3, 9))
        if seconds < 120:
            return f"{seconds}s"
        if seconds < 600:
            minutes, rest = divmod(seconds, 60)
            return f"{minutes}m{rest}s" if rest else f"{minutes}m"
        return f"{seconds // 60}m"

    def apply(self, text):
        rng = self.rng
        text = re.sub(r"containerd://[0-9a-f]{64}", lambda m: "containerd://" + "".join(rng.choice("0123456789abcdef") for _ in range(64)), text)

        def uid(m):
            if m.group(0) not in self.uids:
                self.uids[m.group(0)] = "-".join("".join(rng.choice("0123456789abcdef") for _ in range(n)) for n in (8, 4, 4, 4, 12))
            return self.uids[m.group(0)]
        text = re.sub(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", uid, text)

        def iso(m):
            t = self.when(*m.group(1, 2, 3, 4, 5, 6))
            return t.strftime("%Y-%m-%dT%H:%M:%S") + "." + "".join(rng.choice("0123456789") for _ in range(9)) + "Z"
        text = re.sub(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})\.\d{9}Z", iso, text)

        def plain(m):
            t = self.when(*m.group(1, 2, 3, 4, 5, 6))
            return t.strftime("%Y-%m-%d %H:%M:%S") + "," + "".join(rng.choice("0123456789") for _ in range(3))
        text = re.sub(r"(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2}),\d{3}", plain, text)

        def rfc(m):
            sign = 1 if m.group(8)[0] == "+" else -1
            zone = timezone(sign * timedelta(hours=int(m.group(8)[1:3]), minutes=int(m.group(8)[3:5])))
            t = datetime(int(m.group(4)), MONTHS.index(m.group(3)) + 1, int(m.group(2)), int(m.group(5)), int(m.group(6)), int(m.group(7)), tzinfo=zone)
            t += timedelta(seconds=self.shift)
            return f"{DAYS[t.weekday()]}, {t.day:02d} {MONTHS[t.month - 1]} {t.year} {t.hour:02d}:{t.minute:02d}:{t.second:02d} {m.group(8)}"
        text = re.sub(r"([A-Z][a-z]{2}), (\d{2}) ([A-Z][a-z]{2}) (\d{4}) (\d{2}):(\d{2}):(\d{2}) ([+-]\d{4})", lambda m: rfc(re.match(
            r"([A-Z][a-z]{2}), (\d{2}) ([A-Z][a-z]{2}) (\d{4}) (\d{2}):(\d{2}):(\d{2}) ([+-]\d{4})", m.group(0))), text)

        def ages(m):
            first = self.age(m.group(1))
            if m.group(2):
                return f"{first} (x{m.group(3)} over {self.age(m.group(4))})"
            return first
        text = re.sub(r"(?<![\w.=+])(\d+[smh](?:\d+s)?)( \(x(\d+) over (\d+[smh](?:\d+s)?)\))?(?=\s{2,})", ages, text)
        text = re.sub(r"-(?=[a-z]*[0-9])([a-z0-9]{8,10})-([a-z0-9]{5})(?![a-z0-9])", lambda m: f"-{self.hash(m.group(1))}-{self.suffix(m.group(2))}", text)
        text = re.sub(r"(?<=[a-z])-(?=[a-z]*[0-9])([a-z0-9]{8,10})(?![a-z0-9-])", lambda m: "-" + self.hash(m.group(1)), text)
        text = re.sub(r"(?<=pod-template-hash=)[a-z0-9]{8,10}", lambda m: self.hash(m.group(0)), text)
        text = re.sub(r"(?<=kube-api-access-)[a-z0-9]{5}", lambda m: self.suffix(m.group(0)), text)

        def ip(m):
            if m.group(0) not in self.ips:
                used = set(self.ips.values())
                for step in range(3, 60):
                    new = f"{m.group(1)}.{m.group(2)}.{m.group(3)}.{(int(m.group(4)) + step + rng.randint(0, 3)) % 200 + 2}"
                    if new not in used and new != m.group(0):
                        self.ips[m.group(0)] = new
                        break
            return self.ips[m.group(0)]
        text = re.sub(r"\b(10|172)\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b", ip, text)
        text = re.sub(r"(TokenExpirationSeconds:\s+)(\d+)", lambda m: m.group(1) + str(rng.randint(3600, 3620)), text)
        return text


def rewrite(record, new_bundle_id, transform):
    out = json.loads(json.dumps(record))
    for message in out["messages"][1:]:
        message["content"] = transform(message["content"])
    out["bundle_id"] = new_bundle_id
    out["record_id"] = f"{new_bundle_id}.diagnose"
    return out


def rename(text):
    for old, new in RENAMES:
        text = text.replace(old, new)
    return text


def make():
    bundles = [load_bundle(folder) for folder in bundle_dirs(SEED_DIR)]
    records, problems = build(bundles, ["diagnose"], TASK, task_builder(TASK))
    assert not problems, problems
    base = {r["bundle_id"]: r for r in records}
    out = list(records)
    for number, ids in RECAPTURES.items():
        for new_id in ids:
            out.append(rewrite(base[f"inc-{number:04d}"], new_id, Volatile(random.Random(f"{SEED}:{new_id}")).apply))
    for number in range(1, 13):
        new_id = f"inc-2{number:03d}"
        out.append(rewrite(base[f"inc-{number:04d}"], new_id, lambda t, n=new_id: Volatile(random.Random(f"{SEED}:{n}")).apply(rename(t))))
    wrong = rewrite(base["inc-0006"], "inc-3006", Volatile(random.Random(f"{SEED}:inc-3006")).apply)
    answer = json.loads(wrong["messages"][2]["content"])
    answer["cause_code"] = "resources.memory-limit-too-low"
    answer["next_check"] = "Compare the container's memory limit with the memory it uses: kubectl -n quayside top pod"
    wrong["messages"][2]["content"] = json.dumps(answer, ensure_ascii=False)
    out.append(wrong)
    out.sort(key=lambda r: r["record_id"])
    ids = [r["record_id"] for r in out]
    # The naive split: a quarter of the records, chosen by record. Four recaptures are put in the validation set on
    # purpose, so that four duplicate groups straddle the split; the fifth group (bp-009) stays whole.
    validation = {f"inc-{n}.diagnose" for n in (1001, 1003, 1005, 1007)}
    rest = [i for i in ids if i not in validation and i not in {f"inc-{n}.diagnose" for n in ("0001", "0003", "0005", "0007", "0009", "1009", "1101")}]
    random.Random(SEED).shuffle(rest)
    validation |= set(rest[: round(len(ids) * 0.25) - len(validation)])
    for record in out:
        record["split"] = "val" if record["record_id"] in validation else "train"
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make the practice set for module 8.")
    parser.add_argument("--out", default="m8/supplied/records-flawed.jsonl")
    args = parser.parse_args(argv)
    records = make()
    rules = dataset.normalise_rules(TASK)
    groups = dataset.duplicate_groups(records, lambda r: dataset.dedupe_key(r, rules))
    across = [g for g in groups if len({r["split"] for r in g}) > 1]
    leaking = dataset.leaks(records, "blueprint_id")
    if len(groups) != 5 or sum(len(g) - 1 for g in groups) != 6 or len(across) != 4 or len(leaking) < 5:
        print(f"the practice set does not have what the lab needs: {len(groups)} groups, {len(across)} across splits, {len(leaking)} leaking blueprints", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(to_line(r) + "\n" for r in records), encoding="utf-8")
    print(f"wrote {out}: {len(records)} records, {len(groups)} duplicate groups ({len(across)} across splits), {len(leaking)} blueprints in both splits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
