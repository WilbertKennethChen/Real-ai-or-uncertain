"""Attach areas after scoring. Region support is a separate sensitivity analysis."""
import csv
from pathlib import Path
from scripts.diagnose_masks import BANDS, band, write_csv

out = Path("docs/member4/results")
def read(name):
    with (out/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))

checks = {r["image_id"]: r for r in read("mask_checks.csv") if r["split"]=="val"}
pairs = read("pairs.csv")
assert set(checks)=={p["edit_id"] for p in pairs} and len(pairs)==58
areas = []
for p in pairs:
    c = checks[p["edit_id"]]
    assert c["original_id"]==p["original_id"]
    for role in ("original","edit"):
        edit = role=="edit"
        valid = edit and c["aligned"]=="1" and c["kind"]!="bbox"
        f = float(c["support_fraction"]) if valid else None
        exact = f if c["kind"]=="segm" else None
        areas.append(dict(image_id=p[role+"_id"],group_id=p["group_id"],
                          subtype=p["subtype"] if edit else ("genuine_scan" if p["subtype"]=="edited_document" else "genuine_photo"),
                          mask_kind=c["kind"] if edit else "none",
                          edited_area_fraction=exact if exact is not None else "",
                          area_bucket=band(exact) if edit else "not_applicable",
                          region_inclusive_fraction=f if valid else "",
                          region_inclusive_bucket=band(f) if edit else "not_applicable"))
    p.update(areas[-1])
assert len({a["image_id"] for a in areas})==116
write_csv(out/"validation_areas.csv",areas)
summary=[]
for field in ("area_bucket","region_inclusive_bucket"):
    for b in BANDS:
        sub=[p for p in pairs if p[field]==b]
        for rule in ("whole","maximum"):
            hits=sum(float(p["edit_"+rule])>=0 for p in sub)
            fp=sum(float(p["original_"+rule])>=0 for p in sub)
            summary.append(dict(grouping=field,band=b,rule=rule,n=len(sub),hits=hits,
                                recall=hits/len(sub) if sub else "",paired_false_flags=fp))
write_csv(out/"recall.csv",summary)
