# Where each number in the report comes from

`check_report_numbers.py` generated this file and checks every row. Paths start at the repository root. The script compares the reported values with the saved evidence. It does not rerun the model.

To rerun the model as well, use the scripts described in `analysis/README.md`. They need the private images and score files.

| Section | Claim | Reported values | Evidence |
|---|---|---|---|
| 2.3, Table 1 | Crops: balanced accuracy, extra edits, extra false flags | 49.14%, 50.00%, 13, 12 | `docs/member3/comparison/primary.csv` |
| 2.3, Table 1 | Referral: 23 deferred, 46 errors in 93, random 46.585 | 23, 46, 93, 46.585 | `docs/member3/comparison/primary.csv` |
| 2.3 | Identical labels in 58 pairs, tied logits in 36 | 58, 36 | `docs/member3/comparison/primary.csv` |
| 2.3, Table 1 | 58 pairs, 37 documents, 21 photos | 58, 37, 21 | `docs/member4/results/fit_metrics.csv` |
| 2.3, Table 1 | 38 pairs with regions below 1%, both 50.00% | 38, 50.00%, 50.00% | `docs/member4/results/fit_metrics.csv` |
| 2.3, Table 1 | 119 more training pairs covered by native crops | 119 | `docs/member4/results/fit_epochs.csv` |
| 2.3, Table 1 | Pilot Brier loss: raw, Platt, prevalence | 0.25495, 0.25001, 0.25000 | `docs/member5/results/comparison.csv` |
| 2.3, Table 1 | Color consistency before and after JPEG 75 | 93.97%, 50.00% | `reports/detail_validation.json` |
| 3, Table 2 | Records by subtype, train | 2155, 641, 953, 372, 684, 348, 5153 | `report_supplement/evidence/split_counts.csv` |
| 3, Table 2 | Records by subtype, validation | 439, 136, 198, 73, 123, 73, 1042 | `report_supplement/evidence/split_counts.csv` |
| 3, Table 2 | Records by subtype, internal | 438, 133, 115, 76, 207, 72, 1041 | `report_supplement/evidence/split_counts.csv` |
| 3, Table 2 | Records by subtype, external | 200, 0, 200, 0, 0, 0, 400 | `report_supplement/evidence/split_counts.csv` |
| 3.1 | Private inventory: train, validation, internal test | 4,226, 856, 1,041 | `report_supplement/evidence/data_sources.csv` |
| 3.1 | Candidates in the private inventory | 8,533 | `docs/DETAIL_MODEL_CARD.md` |
| 3.1 | CLIC and HDR+ additions, train and validation | 193, 58, 734, 128 | `report_supplement/evidence/data_sources.csv` |
| 3.1 | Total internal records, scenes rendered twice | 7,236, 118 | `report_supplement/evidence/data_sources.csv` |
| 6.10 | Internal file formats: AI PNG, genuine total, JPEG, PNG | 470, 571, 402, 169 | `report_supplement/evidence/image_formats.csv` |
| 6.10 | Semi-Truths pairs with a JPEG original and a PNG edit | 171, 171 | `report_supplement/evidence/image_formats.csv` |
| 6.10, Table 13 | Within internal PNG files | 167/169, 467/470, 99.09% | `report_supplement/evidence/image_formats.csv` |
| 3.1 | Internal test: 115 generated photos, 76 generated documents from one source each | 115, 76 | `report_supplement/evidence/image_formats.csv` |
| 3.2 | Internal groups and edit pairs | 762, 279 | `report_supplement/evidence/group_intervals.csv, by_pairs.csv` |
| 3.2 | Hamming distance limit | 4 | `scripts/check_screen.py` |
| 3.3 | External candidates, exclusions and final pairs | 245, 123, 122, 43, 2, 37, 8, 200, 86, 114 | `report_supplement/evidence/external_selection.csv` |
| 3.3 | All external files are PNG | 400 | `report_supplement/evidence/image_formats.csv` |
| 4.1 | Limits: 20 MB, 25 million pixels, 224 and 560 pixel sizes, 128 pixel minimum | 20_000_000, 25_000_000, 224, 560, 128 | `src/preprocessing.py, src/patch_extraction.py, src/decision_policy.py` |
| 4.2 | 147 native features = 20 + 8 + 3 × 38 + 5 | 147 | `models/screen/policy.json` |
| 3.2 | Pilot training images, and matches with either test set | 550, 0, 0 | `report_supplement/evidence/lineage.json` |
| 4.2, 5.1 | Head and optimizer: scale 0.05, clip 6, units 128 and 48, dropout 0.1, rate 0.003, decay 0.001, batch 128, patience 5 | .05, 6, 128, .1, 48, .003, .001, 128, 5 | `scripts/train_screen.py` |
| 5.1 | Selected epoch, last epoch, seed | 16, 21, 42 | `report_supplement/evidence/training_curve.csv, models/screen/policy.json` |
| 5.2 | Validation records, groups and out-of-fold Brier losses | 4,168, 725, 0.10481, 0.10560, 0.24734 | `report_supplement/evidence/calibration_summary.json` |
| 5.2, Eq. 2 | Calibration coefficients | 0.82512926, 0.22858663 | `models/screen/policy.json` |
| 5.2, Table 3 | Binary, research and demo cutoffs | 0.5, 0.07, 0.96, 0.15, 0.8 | `models/screen/policy.json, reports/evaluation.json` |
| 5.2 | Validation limits hold: at most 10% AI passes and 1% genuine flags | True, True | `report_supplement/evidence/validation_robustness.csv` |
| 4.2 | Embedding size and standard deviation floor | 1024, 1e-5 | `scripts/train_screen.py` |
| 5.1 | Epoch limit, weight of originals, HDR+ and WebP qualities | 25, 3, 85, 90, 95, 98, 75, 85, 62.5% | `scripts/train_screen.py, scripts/screen_features.py` |
| 3.2 | 64-bit hash (8 × 8) and two excluded camera groups | 9, 8, 64, 2 | `scripts/check_screen.py, models/screen/policy.json` |
| 2.1 | Proposed DRCT-2M images | 5,000–10,000 | `docs/FINAL_STRATEGY.md` |
| 2.3, Table 1 | Random draws in the pilot comparison | 1,000 | `docs/member6/BASELINE.md` |
| Abstract | Internal random expectation, rounded | 3.24 | `reports/evaluation.json` |
| Abstract, 6.1 | Balanced accuracy and the drop in points | 98.54%, 45.75%, 52.79 | `reports/evaluation.json` |
| 6.1 | Genuine and fully generated photos only | 98.74% | `report_supplement/evidence/by_subtype.csv` |
| 6.1, 6.5, Table 4 | Internal confusion matrix, recalls, accuracy, macro F1, AUROC, Brier | 558, 13, 3, 467, 97.72%, 99.36%, 98.46%, 98.45%, 0.99947, 0.01498 | `reports/evaluation.json` |
| 6.1, 6.5, Table 4 | External confusion matrix, recalls, accuracy, macro F1, AUROC, Brier | 31, 169, 48, 152, 15.50%, 76.00%, 45.75%, 40.29%, 0.59113, 0.45078 | `reports/evaluation.json` |
| 6.2, Table 5 | Genuine photo | 427/438, 97.49%, 7.11%, 326, 111, 1 | `report_supplement/evidence/by_subtype.csv` |
| 6.2, Table 5 | Genuine scan | 131/133, 98.50%, 12.46%, 51, 82, 0 | `report_supplement/evidence/by_subtype.csv` |
| 6.2, Table 5 | Generated photo | 115/115, 100.00%, 99.37%, 0, 4, 111 | `report_supplement/evidence/by_subtype.csv` |
| 6.2, Table 5 | Generated document | 76/76, 100.00%, 99.99%, 0, 0, 76 | `report_supplement/evidence/by_subtype.csv` |
| 6.2, Table 5 | Edited photo | 206/207, 99.52%, 99.43%, 0, 4, 203 | `report_supplement/evidence/by_subtype.csv` |
| 6.2, Table 5 | Edited document | 70/72, 97.22%, 96.02%, 0, 10, 62 | `report_supplement/evidence/by_subtype.csv` |
| 6.2, Table 6 | Internal research decisions and rates | 377, 193, 1, 0, 18, 452, 1/571, 0.18%, 452/470, 96.17% | `reports/evaluation.json` |
| 6.2, Table 6 | External research decisions and rates | 11, 70, 119, 0, 85, 115, 119/200, 59.50%, 115/200, 57.50% | `reports/evaluation.json` |
| 6.2 | 191 fully generated images, 12 of 13 false flags deferred, 92.31% fewer | 191, 12, 92.31% | `reports/evaluation.json` |
| Abstract, 6.3 | Internal errors referred, exact random mean, ratio, random range, correct referrals | 15, 16, 3.2430, 4.63, 0–7, 196, 211 | `reports/evaluation.json` |
| Abstract, 6.3 | External errors referred, exact random mean, ratio, random range, correct referrals | 98, 217, 84.0875, 1.17, 75–94, 57, 155 | `reports/evaluation.json` |
| Abstract, 6.3, Table 7 | Internal false flag | 13, 12, 1, 10.37, −9.37 | `report_supplement/evidence/review_by_error.csv` |
| Abstract, 6.3, Table 7 | Internal ai pass | 3, 3, 0, 2.39, −2.39 | `report_supplement/evidence/review_by_error.csv` |
| Abstract, 6.3, Table 7 | Internal all errors | 16, 15, 1, 12.76, −11.76 | `report_supplement/evidence/review_by_error.csv` |
| Abstract, 6.3, Table 7 | External false flag | 169, 50, 119, 103.51, +15.49 | `report_supplement/evidence/review_by_error.csv` |
| Abstract, 6.3, Table 7 | External ai pass | 48, 48, 0, 29.40, −29.40 | `report_supplement/evidence/review_by_error.csv` |
| Abstract, 6.3, Table 7 | External all errors | 217, 98, 119, 132.91, −13.91 | `report_supplement/evidence/review_by_error.csv` |
| 6.3, Table 8 | balanced accuracy | 98.54 [97.81, 99.20], 45.75 [41.75, 49.75] | `report_supplement/evidence/group_intervals.csv` |
| 6.3, Table 8 | research review rate | 20.27 [17.89, 22.63], 38.75 [34.00, 43.50] | `report_supplement/evidence/group_intervals.csv` |
| 6.3, Table 8 | research selective error | 0.12 [0.00, 0.37], 48.57 [44.11, 53.01] | `report_supplement/evidence/group_intervals.csv` |
| 6.3, Table 8 | research error capture | 93.75 [78.57, 100.00], 45.16 [38.67, 51.29] | `report_supplement/evidence/group_intervals.csv` |
| 6.3, Table 8 | delta false flags per 100 | −0.90 [−1.43, −0.43], +3.87 [+1.54, +6.16] | `report_supplement/evidence/group_intervals.csv` |
| 6.3, Table 8 | delta ai passes per 100 | −0.23 [−0.53, 0.00], −7.35 [−8.91, −5.74] | `report_supplement/evidence/group_intervals.csv` |
| 6.3, Table 8 | delta errors per 100 | −1.13 [−1.71, −0.60], −3.48 [−5.66, −1.20] | `report_supplement/evidence/group_intervals.csv` |
| 6.3 | Bootstrap draws and external pairs | 10,000, 200 | `report_supplement/evidence/group_intervals.csv` |
| 6.3 | Slide values: simulated mean 3.23 and ratio 4.65 | 3.23, 4.65, 10,000 | `report_supplement/evidence/slide_simulation.json` |
| 6.4 | Errors among the most confident half and quarter | 0/520, 89/200, 17/100 | `report_supplement/evidence/risk_coverage.csv` |
| 6.4 | Fixed rule: errors among automatic decisions | 1/830, 0.12%, 119/245, 48.57% | `reports/evaluation.json` |
| 6.5 | Calibration error over ten bins | 4.28%, 44.97%, 5 | `report_supplement/evidence/reliability.csv` |
| 6.6 | Mean scores: genuine photos internal and external, external generated | 7.11%, 81.90%, 77.30% | `report_supplement/evidence/by_subtype.csv` |
| 6.6 | Top score bin and precision of external flags | 98.85%, 117/257, 45.53%, 140, 119, 21, 458/460, 115/234, 49.15% | `report_supplement/evidence/reliability.csv, by_band.csv` |
| 6.7, Table 9 | edited photo | 207, 207, 199, 203, 4 | `report_supplement/evidence/by_pairs.csv, by_subtype.csv, by_origin.csv` |
| 6.7, Table 9 | edited document | 72, 72, 70, 62, 10 | `report_supplement/evidence/by_pairs.csv, by_subtype.csv, by_origin.csv` |
| 6.7, Table 9 | Midjourney v5 | 114, 105, 20, 112, 2 | `report_supplement/evidence/by_pairs.csv, by_subtype.csv, by_origin.csv` |
| 6.7, Table 9 | DALL-E 3 | 86, 14, 6, 3, 83 | `report_supplement/evidence/by_pairs.csv, by_subtype.csv, by_origin.csv` |
| 6.7 | Pairs ordered correctly by generator | 92.11%, 16.28% | `report_supplement/evidence/by_pairs.csv` |
| 6.7 | All pairs, and DALL-E 3 detections | 279, 269, 119, 200, 26, 38, 48 | `report_supplement/evidence/by_pairs.csv, by_origin.csv` |
| 6.8 | Validation balanced accuracy under four conditions, largest drop | 98.94%, 86.29%, 78.30%, 71.49%, 27.45 | `report_supplement/evidence/validation_robustness.csv` |
| 6.8, Figure 6 | Generated and edited documents detected, of 73 | 73, 72, 73, 8, 73, 13, 70, 3 | `report_supplement/evidence/validation_robustness.csv` |
| 6.8 | Recompressed edits passed, reviewed, flagged | 6, 67, 0 | `report_supplement/evidence/validation_robustness.csv` |
| 6.8 | Referrals before and after JPEG 75 | 190/1,042, 861/1,042 | `report_supplement/evidence/validation_robustness.csv` |
| 6.8, Table 10 | Internal research | 211 (20.27%), 79.73%, 1, 0, 1/830 | `reports/evaluation.json` |
| 6.8, Table 10 | Internal demo replay | 112 (10.76%), 89.24%, 2, 0, 2/929 | `reports/evaluation.json` |
| 6.8, Table 10 | External research | 155 (38.75%), 61.25%, 119, 0, 119/245 | `reports/evaluation.json` |
| 6.8, Table 10 | External demo replay | 102 (25.50%), 74.50%, 149, 7, 156/298 | `reports/evaluation.json` |
| 6.8 | Demo differences, AI flags, DALL-E 3 passes, checks if flags are verified | 99, 1, 53, 30, 7, 452, 464, 115, 127, 7, 389, 378, 11 | `reports/evaluation.json, report_supplement/evidence/by_origin.csv` |
| 6.9, Table 11 | Global RGB | 14/58, 43/58, 49.14%, 28/58, 0 | `docs/member3/comparison/primary.csv, reports/comparisons.json, reports/detail_validation.json` |
| 6.9, Table 11 | RGB with local crops | 2/58, 56/58, 50.00%, 12/58, 36 | `docs/member3/comparison/primary.csv, reports/comparisons.json, reports/detail_validation.json` |
| 6.9, Table 11 | Peak color inconsistency | 50/58, 48/58, 84.48%, 50/58, 8 | `docs/member3/comparison/primary.csv, reports/comparisons.json, reports/detail_validation.json` |
| 6.9, Table 11 | Color map classifier | 54/58, 55/58, 93.97%, 57/58, 0 | `docs/member3/comparison/primary.csv, reports/comparisons.json, reports/detail_validation.json` |
| 6.9, Table 11 | Color map after JPEG 75 | 58/58, 0/58, 50.00%, 0/58, 58 | `docs/member3/comparison/primary.csv, reports/comparisons.json, reports/detail_validation.json` |
| 6.9, Table 12 | Internal, global view | 98.98%, 8, 3, 174, 1, 0 | `report_supplement/evidence/view_comparison.csv` |
| 6.9, Table 12 | Internal, all views | 98.54%, 13, 3, 211, 1, 0 | `report_supplement/evidence/view_comparison.csv` |
| 6.9, Table 12 | External, global view | 43.25%, 161, 66, 167, 101, 8 | `report_supplement/evidence/view_comparison.csv` |
| 6.9, Table 12 | External, all views | 45.75%, 169, 48, 155, 119, 0 | `report_supplement/evidence/view_comparison.csv` |
| Abstract, 6.9 | Adding crops: internal change, external gain, labels changed, net correct, extra false flags, gap without crops | 0.44, 2.50, 5, 26, 18, 8, 10, 18, 55.73 | `report_supplement/evidence/view_comparison.csv` |
| 6.9 | Images where a crop raised the score | 780, 351 | `report_supplement/evidence/by_kind.csv` |
| Abstract, 6.10 | Share of the drop from each class | 41.11, 11.68, 77.87% | `reports/evaluation.json` |
| 6.10, Table 13 | File format alone | 85.20%, 50.00% | `report_supplement/evidence/image_formats.csv` |
| Abstract, 6.10, Table 13 | One inconsistent pixel, internal | 541/571, 470/470, 97.37% | `report_supplement/evidence/jpeg_trace_rule.csv` |
| Abstract, 6.10, Table 13 | One inconsistent pixel, external | 0/200, 200/200, 50.00% | `report_supplement/evidence/jpeg_trace_rule.csv` |
| 6.10 | Agreement between the pixel rule and FrameCheck | 999/1,041 | `report_supplement/evidence/jpeg_agreement.csv` |
| 6.10, Table 14 | Red +1 | 3,856,719, 3,197,269, 82.90% | `src/detail.py` |
| 6.10, Table 14 | Green +1 | 3,856,711, 3,856,711, 100.00% | `src/detail.py` |
| 6.10, Table 14 | Blue +1 | 3,856,722, 3,286,752, 85.22% | `src/detail.py` |
| 6.10, Table 14 | All three channels +1 | 3,826,413, 0, 0.00% | `src/detail.py` |
| 6.11, Table 15 | Internal original | 98.54%, 0.9995, 377 / 193 / 1, 0 / 18 / 452 | `report_supplement/evidence/jpeg_rescore.csv` |
| 6.11, Table 15 | Internal jpeg95 | 57.01%, 0.6150, 304 / 265 / 2, 177 / 283 / 10 | `report_supplement/evidence/jpeg_rescore.csv` |
| 6.11, Table 15 | Internal jpeg75 | 67.45%, 0.8047, 145 / 425 / 1, 8 / 444 / 18 | `report_supplement/evidence/jpeg_rescore.csv` |
| 6.11, Table 15 | External original | 45.75%, 0.5911, 11 / 70 / 119, 0 / 85 / 115 | `report_supplement/evidence/jpeg_rescore.csv` |
| 6.11, Table 15 | External jpeg95 | 62.50%, 0.9755, 194 / 6 / 0, 42 / 156 / 2 | `report_supplement/evidence/jpeg_rescore.csv` |
| 6.11, Table 15 | External jpeg75 | 72.25%, 0.8904, 39 / 161 / 0, 3 / 196 / 1 | `report_supplement/evidence/jpeg_rescore.csv` |
| 6.11 | Images in each condition | 1,441 | `reports/evaluation.json` |
| 6.11, Figure 7 | Internal minus external, original | +52.79, +52.99 | `report_supplement/evidence/jpeg_rescore.csv, report_supplement/evidence/jpeg_subgroups.csv` |
| 6.11, Figure 7 | Internal minus external, jpeg95 | −5.49, +0.75 | `report_supplement/evidence/jpeg_rescore.csv, report_supplement/evidence/jpeg_subgroups.csv` |
| 6.11, Figure 7 | Internal minus external, jpeg75 | −4.80, +0.14 | `report_supplement/evidence/jpeg_rescore.csv, report_supplement/evidence/jpeg_subgroups.csv` |
| 6.11 | Internal photos after JPEG 95 and 75 | 417/438, 36/115, 63.25%, 398/438, 62/115, 72.39% | `report_supplement/evidence/jpeg_subgroups.csv` |
| 6.11 | Edited documents still detected after JPEG 95 and 75 | 1/72, 0/72 | `report_supplement/evidence/jpeg_subgroups.csv` |
| 6.11 | JPEG 95: genuine flags that passed or went to review, AI passes that had been flags | 114, 5, 172, 177 | `report_supplement/evidence/jpeg_transitions.csv` |
| 6.11 | External generated photos detected and passed at JPEG 95 | 51/200, 42 | `report_supplement/evidence/jpeg_rescore.csv` |
| 6.11 | External referrals and AI flags at JPEG 75 | 357/400, 89.25%, 1 | `report_supplement/evidence/jpeg_rescore.csv` |
| 7.1 | Referrals per deferred error, scans and photos referred | 14, 82/133, 111/438 | `report_supplement/evidence/by_subtype.csv` |
| 7.1 | Scans by source: AIForge-Doc-v2 referred, FUNSD passed | 82, 17 | `report_supplement/evidence/by_origin.csv` |
| 7.1 | Genuine images passed automatically | 5.50%, 66.02% | `reports/evaluation.json` |
| 7.1 | Wilson intervals for 1/438 and 0/133 | 0.04, 1.28, 0, 2.81 | `reports/evaluation.json` |
| 7.1 | Cost comparison: 15.4875r − 29.40, break-even, extra cost at r = 2 | 15.4875, 29.40, 1.90, 1.58 | Arithmetic from Table 7 |
| 7.1 | Photos staff would check: policy and random referral | 234, 389, 351.61 | Arithmetic from Tables 4 and 6 |
| 7.2 | Model size, latency, memory and setup | 6.21, 52.37, 206.03, 313.39, 20, 120, 4, True | `reports/benchmark.json` |
| 7.3, Table 16 | Version A, mean (standard deviation) over five seeds | 68.78 (0.23), 70.30 (0.27) | `report_supplement/evidence/ablation_fits.csv` |
| 7.3, Table 16 | Version B, mean (standard deviation) over five seeds | 67.48 (0.27), 78.40 (0.89) | `report_supplement/evidence/ablation_fits.csv` |
| 7.3, Table 16 | Version C, mean (standard deviation) over five seeds | 98.29 (0.60), 41.95 (3.13) | `report_supplement/evidence/ablation_fits.csv` |
| 7.3, Table 16 | Version D, mean (standard deviation) over five seeds | 98.31 (0.27), 45.60 (2.97) | `report_supplement/evidence/ablation_fits.csv` |
| Abstract, 7.3, 8 | B − A, internal and external | −1.31 [−3.35, 0.69], +8.10 [+3.40, +12.85] | `report_supplement/evidence/ablation_differences.csv` |
| Abstract, 7.3, 8 | C − A, internal and external | +29.50 [+27.30, +31.70], −28.35 [−34.70, −22.10] | `report_supplement/evidence/ablation_differences.csv` |
| Abstract, 7.3, 8 | D − B, internal and external | +30.83 [+28.50, +33.12], −32.80 [−38.05, −27.55] | `report_supplement/evidence/ablation_differences.csv` |
| 7.3 | External genuine recall without and with native features, and B's false flags | 69.80%, 15.70%, 30.20% | `report_supplement/evidence/ablation_fits.csv` |
| 7.3 | Internal AI recall of B | 58.00% | `report_supplement/evidence/ablation_fits.csv` |
| 7.3 | Version D with seed 42 repeats the Screen v2 results | 558, 467, 31, 152, 16 | `report_supplement/evidence/ablation_fits.csv, reports/evaluation.json` |
| 7, 8 | Planning targets (goals, not results) | 70%, 80%, 1%, 3 MB, 500 ms | `report_supplement/course/model_spec.md` |
