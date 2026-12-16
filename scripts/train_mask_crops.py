"""Equal-budget Member 1 head-only experiment. Default mode only counts views."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from src.mask_crops import paired_view
from scripts.diagnose_masks import write_csv

out = Path("docs/member4/results")

def plan(checks):
    rows=[]
    for arm in ("grid","mixture"):
        for epoch in range(5):
            c=Counter()
            for r in checks:
                if r["split"]!="train":
                    continue
                if arm=="mixture" and epoch%2==0 and r["native_positive"]=="1":
                    c["native"]+=1
                elif int(r["grid_positive"] or 0)>0:
                    c["grid"]+=1
                else:
                    c["fallback"]+=1
            rows.append(dict(arm=arm,epoch=epoch+1,grid=c["grid"],native=c["native"],
                             fallback=c["fallback"],local_positive=c["grid"]+c["native"],
                             views=4*sum(c.values())))
    return rows

def run(z, checks, coursework):
    from src.dataset import view_tensor
    from src.model import build_model
    from src.train import _train_one_epoch, evaluate_images, ImageViewsSample
    from src.preprocessing import build_global_view, decode_image
    from src.patch_extraction import build_local_views
    from src.scores import write_scores_jsonl
    import torch
    from torch.utils.data import DataLoader

    def table(name):
        return list(csv.DictReader(io.StringIO(z.read("member4_handoff/"+name+".csv").decode("utf-8-sig"))))
    manifest=table("manifest")
    images={r["image_id"]:r for r in manifest}
    mappings={r["image_id"]:r for r in table("mask_mapping") if r["split"]=="train"}
    train=[r for r in checks if r["split"]=="train"]
    if len(train)!=275 or set(mappings)!={r["image_id"] for r in train}:
        raise ValueError("Re-audit changed cohort")
    def checked(r, key, sha):
        data=z.read(r[key])
        if hashlib.sha256(data).hexdigest()!=r[sha]:
            raise ValueError("Checksum mismatch")
        return data
    def image(r):
        return decode_image(checked(r,"relative_path","sha256"))
    def approved(r):
        return ((coursework or r["mask_supervision_ready"].lower()=="true") and
                r["license_hold"].lower()=="false" and r["training_ready"].lower()=="true")
    if not any(approved(r) and r["mask_type"]!="bbox" for r in mappings.values()):
        raise ValueError("No released training masks in handoff")
    if {r["group_id"] for r in manifest if r["split"]=="train"} & {r["group_id"] for r in manifest if r["split"]=="val"}:
        raise ValueError("Group overlap")
    validation=[]
    for r in manifest:
        if r["split"]=="val":
            im=image(r)
            validation.append(ImageViewsSample(r["image_id"],r["group_id"],"val",int(r["label"]),
                r["subtype"],view_tensor(build_global_view(im)),[view_tensor(v) for v in build_local_views(im)]))
    if len(validation)!=116:
        raise ValueError("wrong validation cohort")
    root=Path("outputs/m4/fit")
    root.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    device=torch.device("cpu")
    # Cache deterministic views once. Both arms receive the same examples in the same order.
    cache=[]
    for c in train:
        r=mappings[c["image_id"]]
        a,b=images[c["original_id"]],images[c["image_id"]]
        if any(t["split"]!="train" or t["training_ready"].lower()!="true"
               or t["license_hold"].lower()!="false" for t in (a,b)):
            raise ValueError("ineligible pair")
        if a["group_id"]!=b["group_id"] or r["original_image_id"]!=a["image_id"]:
            raise ValueError("pair mismatch")
        orig,edit=image(a),image(b)
        ok=approved(r) and c["aligned"]=="1" and c["kind"]!="bbox"
        mask=None
        if ok:
            mask=ImageOps.exif_transpose(Image.open(io.BytesIO(checked(r,"mask_path","mask_sha256")))).convert("L")
        whole=(build_global_view(orig),build_global_view(edit),"global")
        grids=[whole]
        native=whole
        if ok:
            from src.mask_crops import local_labeler
            views=build_local_views(edit)
            indices=[i for i,v in enumerate(views) if local_labeler(r,v,mask,approved=True)==1]
            if len(indices)!=int(c["grid_positive"]):
                raise ValueError("Grid count mismatch")
            if indices:
                clean=build_local_views(orig)
                grids=[(clean[i],views[i],"grid") for i in indices]
            native=paired_view(orig,edit,mask,r,arm="mixture",epoch=0,approved=True)
            if int(native[2]=="native")!=int(c["native_positive"]):
                raise ValueError("Native count mismatch")
        cache.append((whole,grids,native))
        if len(cache)%50==0:
            print("Cached pairs",len(cache),flush=True)
    for arm in ("grid","mixture"):
        torch.manual_seed(42)
        model=build_model(pretrained=True).to(device)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.0001)
        history=[]
        for epoch in range(5):
            data=[]
            counts=Counter()
            for whole,grids,native in cache:
                x,y,kind=grids[(epoch//2)%len(grids)]
                if arm=="mixture" and epoch%2==0 and native[2]=="native":
                    x,y,kind=native
                counts[kind]+=1
                data.extend([(view_tensor(whole[0]),0),(view_tensor(whole[1]),1),
                             (view_tensor(x),0),(view_tensor(y),1)])
            loader=DataLoader(data,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(42+epoch))
            loss=_train_one_epoch(model,loader,opt,torch.nn.BCEWithLogitsLoss(),device)
            print(arm,epoch+1,loss,counts,flush=True)
            history.append(dict(epoch=epoch+1,loss=loss,views=len(data),counts=dict(counts)))
        path=root/(arm+".pth")
        torch.save(model.state_dict(),path)
        ba,scores=evaluate_images(model,validation,device,run_id="m4_"+arm,
            model_version=hashlib.sha256(path.read_bytes()).hexdigest(),
            manifest_version=hashlib.sha256(z.read("member4_handoff/manifest.csv")).hexdigest())
        write_scores_jsonl(scores,root/(arm+".jsonl"))
        (root/(arm+".json")).write_text(json.dumps(dict(history=history,balanced_accuracy=ba),indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fit",type=Path,help="Approved development archive")
    parser.add_argument("--local-coursework",action="store_true",help="Use technically verified masks for the authorized local experiment only")
    args=parser.parse_args()
    with (out/"mask_checks.csv").open() as f:
        checks=list(csv.DictReader(f))
    if args.fit:
        with zipfile.ZipFile(args.fit) as z:
            run(z,checks,args.local_coursework)
    else:
        write_csv(out/"projected_views.csv",plan(checks))
