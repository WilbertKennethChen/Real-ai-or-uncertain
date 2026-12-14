"""Run Member 3's frozen predictor using only validation image bytes."""
import csv, io, json, sys, zipfile, subprocess, hashlib
from pathlib import Path
from src.benchmark_views import score_image, load_cpu_checkpoint
from diagnose import SOURCE

path = Path("outputs/m4/models/best_model.pth")
expected = {r["image_id"]:r for r in map(json.loads,subprocess.check_output(["git","show",SOURCE]).splitlines())}
assert {r["model_version"] for r in expected.values()}=={hashlib.sha256(path.read_bytes()).hexdigest()}
score, version = load_cpu_checkpoint(path,1)
with zipfile.ZipFile(sys.argv[1]) as z:
    records = csv.DictReader(io.StringIO(z.read("member4_handoff/manifest.csv").decode()))
    images = {r["image_id"]:r["relative_path"] for r in records if r["split"]=="val"}
    assert images.keys()==expected.keys() and len(images)==116
    errors,flips=[],0
    for key,name in images.items():
        pred=score_image(z.read(name),score,local=True)
        ref=expected[key]
        assert pred["patch_count"]==len(ref["local_logits"])
        errors.append(abs(pred["image_logit"]-ref["image_logit"]))
        flips+=int((pred["image_logit"]>=0)!=(ref["image_logit"]>=0))
result=dict(torch=version,images=len(images),maximum_logit_difference=max(errors),decision_changes=flips)
print(result)
Path("docs/member4/results/replay.json").write_text(json.dumps(result,indent=2)+"\n")
