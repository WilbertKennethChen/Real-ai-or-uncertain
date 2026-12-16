"""Cross-check both saved models using Member 3's image-only scorer."""
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from src.benchmark_views import score_image, load_cpu_checkpoint

root=Path("outputs/m4/fit")
out=Path("docs/member4/results")
runs={}
with zipfile.ZipFile(sys.argv[1]) as z:
    data=z.read("member4_handoff/manifest.csv")
    ids={r["image_id"]:r["relative_path"] for r in csv.DictReader(io.StringIO(data.decode())) if r["split"]=="val"}
    for arm in ("grid","mixture"):
        checkpoint=root/(arm+".pth")
        scorer,version=load_cpu_checkpoint(checkpoint,2)
        raw=(root/(arm+".jsonl")).read_bytes()
        records={x["image_id"]:x for x in map(json.loads,raw.splitlines())}
        assert records.keys()==ids.keys() and len(ids)==116
        errors=[]
        flips=0
        for iid,path in ids.items():
            ref=records[iid]
            pred=score_image(z.read(path),scorer,local=True)
            expected=[ref["global_logit"],*ref["local_logits"]]
            actual=[pred["global_logit"],*pred["local_logits"]]
            assert len(expected)==len(actual)
            errors.extend(abs(a-b) for a,b in zip(expected,actual))
            flips+=int((max(expected)>=0)!=(max(actual)>=0))
        runs[arm]=dict(images=len(ids),views=len(errors),decision_changes=flips,
            max_view_error=max(errors),torch=version,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            scores_sha256=hashlib.sha256(raw).hexdigest(),manifest_sha256=hashlib.sha256(data).hexdigest())
        print(arm,runs[arm],flush=True)
        assert not flips and max(errors)<1e-4
(out/"fit_replay.json").write_text(json.dumps(runs,indent=2)+"\n")
