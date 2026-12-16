"""Offline technical audit. Never changes permissions or fits a model."""
import csv, hashlib, io, sys, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from PIL import Image, ImageOps, ImageChops, ImageDraw
import numpy as np
from src.mask_crops import support, native_box
from src.preprocessing import decode_image
from src.patch_extraction import build_local_views

root = Path("outputs/m4")
out = Path("docs/member4/results")
z = zipfile.ZipFile(sys.argv[1])
def read(name):
    return list(csv.DictReader(io.StringIO(z.read("member4_handoff/"+name+".csv").decode("utf-8-sig"))))
def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def checked(path, digest):
    data = z.read(path)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(path)
    return data

rows = read("manifest")
images = {r["image_id"]:r for r in rows}
pairs = read("mask_mapping")
assert len(images)==len(rows)==666 and len(pairs)==333
assert {r["image_id"] for r in pairs} == {r["image_id"] for r in rows if r["label"]=="1"}
assert len({r["original_image_id"] for r in pairs})==333
groups = defaultdict(list)
for r in pairs:
    assert r["split"] in ("train","val")
    groups[r["split"],r["source_dataset"],r["mask_type"]].append(r)
sample = {r["image_id"] for group in groups.values() for r in sorted(group,
          key=lambda x:hashlib.sha256(("m4-v1/"+x["image_id"]).encode()).digest())[:3]}

def audit(r):
    iid = r["image_id"]
    orig = images[r["original_image_id"]]
    assert orig["label"]=="0" and all(orig[k]==r[k] for k in ["group_id","split"])
    assert all(images[iid][k]==r[k] for k in ["relative_path","sha256","group_id","split"])
    a,b = [decode_image(checked(x["relative_path"], x["sha256"])) for x in (orig,r)]
    m = ImageOps.exif_transpose(Image.open(io.BytesIO(checked(r["mask_path"],r["mask_sha256"])))).convert("L")
    assert a.size==b.size==m.size==(int(r["width"]),int(r["height"]))
    diff = ImageChops.difference(a,b)
    d = np.any(np.asarray(diff)!=0,axis=2)
    s = np.asarray(m)>0
    inside = int((d&s).sum())
    outside = int(d.sum())-inside
    pixels = int(s.sum())
    assert 0<pixels<s.size and d.any()
    m = m.point(lambda v:255 if v else 0)
    kind = r["mask_type"] or "region"
    rec = dict(image_id=iid,original_id=orig["image_id"],split=r["split"],dataset=r["source_dataset"],
               kind=kind,mask_pixels=pixels,total=s.size,changed_inside=inside,changed_outside=outside,
               support_fraction=pixels/s.size,aligned=int(inside>0 and not outside),
               sampled=int(iid in sample),grid_positive="",native_positive="",native_box="")
    if r["split"]=="train" and kind!="bbox" and rec["aligned"]:
        counts = [support(m,v) for v in build_local_views(b)]
        box = native_box(m)
        tile = m.crop(box)
        rec.update(grid_positive=sum(200*n>=v>0 for n,v in counts),
                   native_positive=int(200*np.count_nonzero(tile)>=tile.width*tile.height),native_box=str(box))
    if iid in sample:
        x,y,u,v = m.getbbox()
        margin = max(24,(u-x)//8,(v-y)//8)
        box = max(0,x-margin),max(0,y-margin),min(m.width,u+margin),min(m.height,v+margin)
        overlay = Image.composite(Image.blend(b,Image.new("RGB",b.size,"red"),.45),b,m)
        strip = Image.new("RGB",(960,164),"white")
        ImageDraw.Draw(strip).text((2,0),iid+" "+kind+" "+r["split"],fill="black")
        for i,im in enumerate((a,b,overlay,diff)):
            strip.paste(ImageOps.contain(im.crop(box),(238,144)),(240*i,18))
        strip.save(root/(iid+".png"))
    return rec

with ThreadPoolExecutor(3) as pool:
    results = list(pool.map(audit,pairs))
write(out/"mask_checks.csv",results)
sheet = Image.new("RGB",(960,len(sample)*164))
for i,k in enumerate(sorted(sample)):
    sheet.paste(Image.open(root/(k+".png")),(0,i*164))
sheet.save(root/"review.png")


fields = "image_id group_id split subtype source source_revision provenance generator mask_type license license_status asset_rights_status".split()
ledger = []
for r in pairs:
    if r["image_id"] in sample:
        for item in (images[r["original_image_id"]],r):
            entry = {k:item[k] for k in fields}
            entry.update(mask_available=bool(item["mask_path"]),decision="needs review",
                         reason="Technical check passed. Source rights and human review pending.")
            ledger.append(entry)
write(out/"audit_sample.csv",ledger)
