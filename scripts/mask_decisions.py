"""Separate technical mask scope from the source owner's release flags."""
import csv
import io
import sys
import zipfile
from collections import Counter
from pathlib import Path
from scripts.diagnose_masks import write_csv

out = Path("docs/member4/results")
with zipfile.ZipFile(sys.argv[1]) as archive:
    raw = archive.read("member4_handoff/mask_mapping.csv")
mapping = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
with (out/"mask_checks.csv").open(encoding="utf8") as f:
    checks = {r["image_id"]: r for r in csv.DictReader(f)}
if len(mapping)!=333 or len(checks)!=333 or set(checks)!={r["image_id"] for r in mapping}:
    raise ValueError("Reconcile mapping and audit IDs first")
scope = {("Scam-AI/AIForge-Doc-v2",""): ("region","document_field_only"),
         ("TGIF2","segm"): ("segm","photo_segmentation"),
         ("TGIF2","bbox"): ("bbox","exclude_pixel_supervision")}
decisions=[]
for r in mapping:
    c=checks[r["image_id"]]
    kind,use=scope[r["source"],r["mask_type"]]
    if (kind,c["original_id"],c["split"])!=(c["kind"],r["original_image_id"],r["split"]):
        raise ValueError(r["image_id"])
    if int(c["changed_outside"]) or int(c["changed_inside"])<=0 or c["aligned"]!="1":
        use="reject_alignment"
    decisions.append(dict(image_id=r["image_id"],original_id=c["original_id"],split=c["split"],
        source=r["source"],mask_type=kind,technical_scope=use,
        changed_share_inside_mask=int(c["changed_inside"])/int(c["mask_pixels"]),
        source_mask_supervision_ready=r["mask_supervision_ready"],
        asset_rights_status=r["asset_rights_status"],
        local_study_scope=("evaluation_only" if c["split"]=="val" else
            "global_only" if use in ("exclude_pixel_supervision","reject_alignment") else "crop_selection"),sampled=c["sampled"]))
write_csv(out/"mask_decisions.csv",decisions)
print(Counter((r["technical_scope"],r["split"],r["source_mask_supervision_ready"]) for r in decisions))
