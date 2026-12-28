# FrameCheck · Analysis supplement

This supplement accompanies the Group 9 report on [Screen v2 at 013cc77](https://github.com/WilbertKennethChen/Real-ai-or-uncertain/tree/013cc777b8c84db40e5009cbed5996b388bd73e4). The full repository contains the evaluated model and tests. The supplement holds the analysis code, figures and aggregate measurements separately. It includes the pinned policy and evaluation summaries needed for arithmetic checks. See evidence/README.md for column definitions.

## Check the numbers in the report

Run this from the root of the full repository. It needs Python 3.10 or newer and no packages, images or private data.

    python report_supplement/analysis/check_report_numbers.py

The script recomputes the reported results from the saved tables and compares them with the values printed in the report. NUMBERS.md lists every claim with its evidence file. It checks the calculations. It cannot confirm labels or rerun the model, which needs the private images.

Table 14 is recomputed from the color conversion constants in src/detail.py. Figure 7 plots differences calculated from evidence/jpeg_rescore.csv and evidence/jpeg_subgroups.csv.

The report links to commit 1790b9e. That commit adds demo deployment files to 013cc77 and leaves the evaluated model, policy and evaluation files unchanged.

## Without private data

From the extracted supplement or writing kit, with Python 3.12 and assertions enabled, run the following. The first two commands use the standard library. The last two require Matplotlib. Work in a copy if you want to preserve the original checksums. The plotting commands overwrite generated figures.

    python analysis/check_report.py
    python analysis/review_math.py
    python analysis/plots.py
    python analysis/final_plots.py

Figures in the manuscript use 05_matched_review (Fig. 1), original_figure_2.png from the source manuscript (Fig. 2), 07_risk_coverage (Fig. 3), 08_reliability (Fig. 4), 04_score_shift (Fig. 5) and 06_document_shift (Fig. 6). The other panels are supporting material.

## With authorized private data only

Use Python 3.12 and the pinned inference dependencies. PRIVATE_ROOT contains data and outputs from the experiments. FULL_V2 must be the complete checkout at the measured revision. CHECKS should be a new directory. The first two commands regenerate aggregate CSVs in evidence/. The view comparison prints CSV to standard output. The last two commands write aggregate data to CHECKS. All computations preserve the trained model.

    python analysis/verify_saved.py PRIVATE_ROOT/outputs/screen/revised
    python analysis/final_analysis.py PRIVATE_ROOT/outputs/screen/revised
    python analysis/check_views.py FULL_V2 PRIVATE_ROOT/outputs/screen/revised
    python -B analysis/verify_jpeg.py FULL_V2 PRIVATE_ROOT CHECKS
    python -B analysis/verify_lineage.py FULL_V2 PRIVATE_ROOT PRIVATE_ARCHIVE_ZIP CHECKS

Two more commands produced the source counts and the 10,000-draw comparison shown on the slides. Run both from the repository root. The second needs the private data in place under outputs/.

    python report_supplement/analysis/count_sources.py PRIVATE_ROOT OUTPUT_FOLDER
    python -m scripts.compare_screen_review

The four-way ablation in Table 16 of the report has its own script. Run it from the repository root in the training environment.

    python -m scripts.four_way_ablation

It fits four versions of the classifier with the splits, loss and checkpoint rule used for Screen v2.

| Version | Inputs | Comparison |
|---|---|---|
| A | One whole-image embedding | RGB reference |
| B | Maximum over RGB views | B − A measures the crop effect |
| C | 147 native features | C − A compares representations |
| D | RGB maximum plus the native term | D − B adds native information |

By default it uses five seeds and writes totals to outputs/ablation/. Differences are paired on the same images, with 95% intervals from resampling whole groups. Results from 28 December 2026 are in evidence/ablation_fits.csv and evidence/ablation_differences.csv. Version D with seed 42 repeated the Screen v2 results exactly.

The original test logs contain one saved score per image in internal/original.jsonl and fresh/original.jsonl under the revised output directory. Re-encoding requires the source images and matching manifests, native feature caches and policy. The lineage check also requires the previous diagnostic files, pilot metadata, mask-check records and the approved local candidate inventory for the audit. Access to these inputs is restricted. Individual images, IDs, private paths and scores are excluded from the supplement. No permission to redistribute is implied.

The frozen artifact SHA-256 is 64f1f81fc29d10142b41e85a3cd5bb22493e0b2524245cdbc70ae7e55f4bf602. Policy screen-v2-a272124c3f40aa1d fixes the 0.07 and 0.96 boundaries. The JPEG replay used Pillow 13.0.0, NumPy 2.5.5 and ONNX Runtime 1.32.0. Each JPEG copy was independently encoded from the decoded original with quality 95 or 75 and other Pillow defaults. The one-pixel comparison is a post hoc diagnostic of an existing model cue. It is not a separate trained classifier. The global view retains the same native term and calibration. Both holdouts have already been examined.
