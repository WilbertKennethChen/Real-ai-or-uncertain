"""Reproduce paired validation diagnostics without images or model dependencies."""
import csv
import json
import math
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

SOURCE = "a7575c2b7ca126854b80087f06142dd6338e8ecc:docs/member3/results/scores.jsonl"
BANDS = ("<1%", "1-<5%", "5-<20%", "20-<50%", ">=50%", "unknown")


def reference_scores():
    """Use the packaged validation scores, preserving the original pinned digest."""
    # The pinned Git blob uses CRLF regardless of checkout settings.
    data = Path(SOURCE.split(":", 1)[1]).read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8")
    if sha256(data).hexdigest() != "40e53a855b3eb7b86fed62fdada5c2e8bbcc5cdec6b70b69f876cd189bcc8677":
        raise ValueError("Unexpected Member 3 reference scores")
    return data


def band(fraction):
    if fraction is None:
        return "unknown"
    if not 0 <= fraction <= 1:
        raise ValueError("Invalid edited fraction")
    return BANDS[sum(fraction >= x for x in (.01, .05, .2, .5))]


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pairs(rows):
    groups = defaultdict(dict)
    seen = set()
    for r in rows:
        group, label = r["group_id"], r["label"]
        if (r["split"] != "val" or not group or not r["image_id"]
                or r["image_id"] in seen or label in groups[group]):
            raise ValueError("Expected unique validation pairs")
        seen.add(r["image_id"])
        values = [r["global_logit"], *r["local_logits"]]
        if (not all(map(math.isfinite, values + [r["global_only_logit"]]))
                or max(values) != r["image_logit"]
                or len(values)-1 != len(r["local_boxes_original"])):
            raise ValueError("Invalid logits or boxes")
        groups[group][label] = r
    for group, items in sorted(groups.items()):
        if set(items) != {0, 1}:
            raise ValueError("Incomplete pair")
        g, e = items[0], items[1]
        if (g["subtype"], e["subtype"]) not in {
            ("genuine_scan", "edited_document"), ("genuine_photo", "edited_photo")
        }:
            raise ValueError("Unexpected domains")
        row = dict(group_id=group, subtype=e["subtype"])
        boxes = []
        for prefix, r in (("original", g), ("edit", e)):
            values = [r["global_logit"], *r["local_logits"]]
            i = values.index(max(values))
            box = r["local_boxes_original"][i-1] if i else None
            boxes.append(box)
            row.update({prefix+"_"+k: v for k, v in dict(
                id=r["image_id"], whole=r["global_only_logit"], maximum=max(values),
                winner=f"local_{i}" if i else "global", box=json.dumps(box)
            ).items()})
        row["same_local_box"] = boxes[0] is not None and boxes[0] == boxes[1]
        yield row


def main(out):
    data = reference_scores()
    rows = [json.loads(line) for line in data.splitlines()]
    result = list(pairs(rows))
    if len(result) != 58:
        raise ValueError("Wrong cohort")
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(source=SOURCE, sha256=sha256(data).hexdigest())
    for key in ("model_version", "manifest_version", "run_id"):
        meta[key], = {r[key] for r in rows}
    (out/"input.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
    write_csv(out/"pairs.csv", result)
    write_csv(out/"areas.csv", [
        dict(image_id=r["image_id"], group_id=r["group_id"], subtype=r["subtype"],
             edited_area_fraction="", area_bucket="unknown" if r["label"] else "not_applicable")
        for r in sorted(rows, key=lambda r: r["image_id"])])
    summary = []
    for subtype in ("edited_document", "edited_photo", "all"):
        subset = [r for r in result if subtype in ("all", r["subtype"])]
        for key in ("whole", "maximum"):
            scores = [(r["original_"+key], r["edit_"+key]) for r in subset]
            summary.append(dict(
                subtype=subtype, rule=key, pairs=len(scores),
                edit_higher=sum(e > g for g,e in scores),
                equal=sum(e == g for g,e in scores),
                edit_lower=sum(e < g for g,e in scores),
                genuine_false_positive=sum(g >= 0 for g,e in scores),
                edit_true_positive=sum(e >= 0 for g,e in scores),
                both_correct=sum(g < 0 <= e for g,e in scores),
                both_wrong=sum(e < 0 <= g for g,e in scores),
                same_winning_local_box=sum(r["same_local_box"] for r in subset) if key=="maximum" else "",
                tied_same_local_box=sum(r["same_local_box"] and r["original_maximum"]==r["edit_maximum"]
                                        for r in subset) if key=="maximum" else ""))
    write_csv(out/"comparison.csv", summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
