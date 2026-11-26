# Datasets for Real, AI, or Uncertain

Start with **Tiny-GenImage**. Its generator labels let us train on Stable Diffusion 1.5 and ADM, then test on Midjourney and BigGAN. Keep both test generators out of training, calibration, and threshold selection. Include separate real photos in each split and check for duplicates across splits.

| Dataset | Links | Project use |
| --- | --- | --- |
| **Tiny-GenImage** | [Hugging Face](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) · [Kaggle source](https://www.kaggle.com/datasets/yangsangtai/tiny-genimage) | First experiment with real/AI labels and generator IDs. |
| Full GenImage | [Official GitHub](https://github.com/GenImage-Dataset/GenImage) · [Google Drive files](https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS?usp=sharing) | Larger benchmark with eight generators and real ImageNet photos. |
| Unbiased GenImage | [Preprocessing guide](https://www.unbiased-genimage.org/) · [Harvard Dataverse files and metadata](https://doi.org/10.7910/DVN/AKDIHF) | Check whether JPEG compression or image size is driving predictions. |
| **B-Free Extended Synthbuster** | [Download files](https://www.grip.unina.it/download/prog/B-Free/extended_synthbuster/) · [Dataset description](https://grip-unina.github.io/B-Free/#dataset-of-new-generators) | Optional external test with FLUX, Stable Diffusion 3.5, and real RAISE photos. |
| Synthbuster + RAISE-1k | [Synthbuster on Zenodo](https://zenodo.org/records/10066460) · [RAISE-1k real photos](https://loki.disi.unitn.it/RAISE/download.html) | Nine generators, including DALL·E 3, Adobe Firefly, and SDXL. Download the real photos separately. |
| Community Forensics | [Small](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small) · [Full](https://huggingface.co/datasets/OwensLab/CommunityForensics) · [Evaluation set](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval) | Broader generator coverage. The Small release includes real images. |
| WildFake | [ModelScope files](https://www.modelscope.cn/datasets/hy2628982280/WildFake) · [Official GitHub](https://github.com/hy-zpg/AIGC-Image-Detection-Dataset) | Large collection for experiments that need more generator diversity. |
| AIGCDetectBenchmark | [Official GitHub](https://github.com/Ekko-zn/AIGCDetectBenchmark) · [Hugging Face repack](https://huggingface.co/datasets/TheKernel01/AIGC-Detection-Benchmark) | Alternative real/AI benchmark with generator metadata. |
| ForenSynths | [Dataset downloads](https://github.com/PeterWang512/CNNDetection#3-dataset) | Earlier CNN and GAN image synthesis benchmark. |
| UniversalFakeDetect | [Dataset downloads](https://github.com/WisconsinAIVision/UniversalFakeDetect#data) | GAN and diffusion test data. Some images come from ForenSynths. |
| WildRF | [Dataset download](https://github.com/barcavia/RealTime-DeepfakeDetection-in-the-RealWorld#datasets) | Tests on real and AI images collected from social platforms. |
| Chameleon | [Dataset access instructions](https://github.com/shilinyan99/AIDE#-chameleon) | Challenging images collected online. Access requires an email request to the authors. |
| CIFAKE | [Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) · [Authors’ GitHub](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images) | A quick training pipeline check with Real and Fake labels. |

For an external test, keep the thresholds chosen on Tiny-GenImage validation fixed. Compare false AI accusations, coverage, and mistakes by generator.
