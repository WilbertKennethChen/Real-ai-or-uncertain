"""Regenerate evidence/data_sources.csv and evidence/external_selection.csv. Totals only.

    python report_supplement/analysis/count_sources.py PRIVATE_ROOT OUTPUT_FOLDER

PRIVATE_ROOT holds data/ and outputs/screen/revised/. Run it from the repository root,
because the list of pairs removed by the scope review is read from scripts/check_screen.py.
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

private, out = Path(sys.argv[1]), Path(sys.argv[2])
policy = json.loads(Path("models/screen/policy.json").read_text(encoding="utf-8-sig"))
excluded = set(next(iter(policy["artifacts"].values()))["excluded_groups"])


def read(path):
    with (private / "data" / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


counts, scenes = Counter(), Counter()
for part, path in (("private inventory", "supervised/development.csv"), ("private inventory", "supervised/test.csv"),
                   ("mobile", "mobile/development.csv"), ("camera", "camera/development.csv")):
    for r in read(path):
        if part == "camera" and r["group_id"] in excluded:
            continue
        counts[part, r["split"], r["subtype"], r["source"]] += 1
        if part == "camera" and r["split"] == "train" and r["subtype"] == "genuine_photo":
            scenes[r["group_id"]] += 1

pairs = [r for r in read("external_pairs/fresh.csv") if r["label"] == "1"]
script = Path("scripts/check_screen.py").read_text(encoding="utf-8")
listed = script[script.index("OMIT_FRESH = {"):]
scope = len(re.findall(r"\d+", listed[listed.index("{"):listed.index("}")]))
saved = (private / "outputs/screen/revised/fresh/original.jsonl").read_text(encoding="utf-8").splitlines()
final = Counter(r["generator"] for r in map(json.loads, saved) if r["label"] == 1)
candidates = Counter(r["generator"] for r in pairs)
selection = [("candidate pairs", len(pairs)), ("candidate DALL-E 3", candidates["DALL-E 3"]),
             ("candidate Midjourney v5", candidates["Midjourney v5"]), ("removed by scope", scope),
             ("removed by near match", len(pairs) - scope - sum(final.values())),
             ("final DALL-E 3", final["DALL-E 3"]), ("final Midjourney v5", final["Midjourney v5"]),
             ("training scenes with two renderings", sum(n == 2 for n in scenes.values()))]

out.mkdir(parents=True, exist_ok=True)
for name, head, table in (("data_sources.csv", ("part", "split", "subtype", "source", "images"), [(*k, n) for k, n in sorted(counts.items())]),
                          ("external_selection.csv", ("item", "count"), selection)):
    with (out / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(head)
        writer.writerows(table)
    print("Wrote", out / name)
