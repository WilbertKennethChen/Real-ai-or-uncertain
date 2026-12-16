# Offline screening

Run from the repository root with the packages in `requirements-inference.txt`.
Keep `screen.onnx` and `policy.json` together.

```sh
python -m src.inference --image photo.jpg
```

```python
from src.inference import predict_image

result = predict_image("scan.png", known_out_of_scope=False)
```

The score estimates the model's AI signal on the development distribution.
A flag requests verification. A pass carries no guarantee of authenticity.
Use review for known screenshots, artwork, recaptures and other excluded content.
The model is for private academic evaluation. Processing artifacts can dominate
the score, especially on new generators, recompressed files and small edits.

## Reproduce the selected model

Use a clean output directory and Python 3.12 with `requirements.txt`. Only the
camera preparation step requires `rawpy==0.28.0`. Data downloads are separate
from offline inference. Keep images, private manifests and caches local.

- Member 2 prepares the reviewed inventory, [CLIC](https://archive.compression.cc/2019/challenge/) and [HDR+ controls](https://huggingface.co/datasets/Liangzhi-Li/raw-photo-assets).
  Acceptance here records AI-assisted experiment selection. Rights and human
  approval remain outstanding. Related derivatives share a group.
- Members 3 and 4 produce the global view, up to nine local views and native
  texture features. The private archive lacks approved masks. Training uses
  image labels and the maximum view logit. It assigns no edit labels to patches.
- Members 1, 5 and 6 fit the shared classifier, calibrate on grouped validation
  data and freeze two advisory cutoffs. The base is the repository FP32
  MobileNetV3-Small. Fixed test conditions never choose the thresholds.

```sh
python -m scripts.curate_private "PATH_TO_PRIVATE_ZIP"
python -m scripts.mobile_photos --count 260
python -m scripts.mobile_photos --prepare
python -m scripts.camera_controls
python -m scripts.camera_controls --render
python -m scripts.camera_controls --prepare
python -m scripts.screen_features --kinds fp32 native
python -m scripts.screen_features --root data/mobile --out outputs/screen/mobile --kinds fp32 native
python -m scripts.screen_features --root data/camera --out outputs/screen/camera --kinds fp32 native
python -m scripts.train_screen --mobile data/mobile --camera data/camera --variant fp32 --out outputs/screen/revised
python -m scripts.freeze_screen outputs/screen/revised --candidate fp32 --destination outputs/screen/revised/package
```

To evaluate the shipped model, use the following commands. The two
[Synthbuster and RAISE inventories](https://huggingface.co/datasets/Irma-5/Synthbuster_compressed)
have disjoint prompt groups. The first revealed a processing shortcut in the
earlier model. Only the second was a fresh test for this revision.

```sh
python -m scripts.curate_private "PATH_TO_PRIVATE_ZIP" --test
python -m scripts.check_screen --split test --out outputs/screen/revised/internal
python -m scripts.external_pairs --pairs 215
python -m scripts.external_pairs --fresh --pairs 245
python -m scripts.check_screen --split fresh --out outputs/screen/revised/fresh
```
