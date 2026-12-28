"""Check the numbers in the final report against files saved in this repository.

    python report_supplement/analysis/check_report_numbers.py

Run it from anywhere inside the full repository. It needs only Python 3.10 or newer:
no packages, no images and no private data. Each line recomputes one group of reported
values from a saved table, or reads it from the code, and compares it with the text of
the report. The script fails if any value differs. NUMBERS.md lists the same claims.

    --write-map    also rewrite NUMBERS.md from the list below
"""
import csv
import json
import math
import re
import sys
from math import comb
from pathlib import Path
from statistics import fmean, stdev

SUP = Path(__file__).resolve().parents[1]
REPO = SUP.parent
EV = "report_supplement/evidence/"


def rows(path, **where):
    with (REPO / path).open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())]


def one(path, **where):
    found = rows(path, **where)
    if len(found) != 1:
        raise ValueError(f"Expected one row in {path} for {where}")
    return found[0]


def load(path):
    return json.loads((REPO / path).read_text(encoding="utf-8-sig"))


def code(path, pattern):
    """Values captured by a pattern in a source file."""
    found = re.search(pattern, (REPO / path).read_text(encoding="utf-8"))
    if not found:
        raise ValueError(f"{pattern!r} not found in {path}")
    return found.groups()


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def num(x):
    return f"{int(x):,}"


def signed(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


CHECKS = []


def check(section, claim, source, reported, computed):
    CHECKS.append((section, claim, source, [str(v) for v in reported], [str(v) for v in computed]))


EVAL, BENCH = load("reports/evaluation.json"), load("reports/benchmark.json")["screen_v2_fp32"]
POLICY = load("models/screen/policy.json")
META = next(iter(POLICY["artifacts"].values()))
NAME = {"internal": "Internal", "fresh": "External"}
CON = {c: EVAL[c]["binary"]["confusion"] for c in NAME}
N = {c: sum(CON[c].values()) for c in NAME}
ERR = {c: CON[c]["fp"] + CON[c]["fn"] for c in NAME}
K = {c: EVAL[c]["research"]["review_count"] for c in NAME}


def balanced(q):
    return (q["tn"] / (q["tn"] + q["fp"]) + q["tp"] / (q["tp"] + q["fn"])) / 2


def wilson(h, n, z=1.959963984540054):
    p, d = h / n, 1 + z * z / n
    c, s = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0, (c - s) / d), (c + s) / d


def random_range(n, e, k):
    """Central 95% range of forced errors in a uniform sample of k of n images."""
    total, low, high = 0, None, None
    for x in range(min(e, k) + 1):
        total += comb(e, x) * comb(n - e, k - x) / comb(n, k)
        low = x if low is None and total >= .025 else low
        high = x if high is None and total >= .975 else high
    return f"{low}–{high}"


# ---------------------------------------------------------------- 2. Pilot study
P = {r["method"]: r for r in rows("docs/member3/comparison/primary.csv")}
w, c = P["whole"], P["patches"]
check("2.3, Table 1", "Crops: balanced accuracy, extra edits, extra false flags", "docs/member3/comparison/primary.csv",
      ["49.14%", "50.00%", 13, 12],
      [pct(float(w["balanced_accuracy"])), pct(float(c["balanced_accuracy"])), int(c["edits_flagged"]) - int(w["edits_flagged"]), int(c["genuine_flagged"]) - int(w["genuine_flagged"])])
check("2.3, Table 1", "Referral: 23 deferred, 46 errors in 93, random 46.585", "docs/member3/comparison/primary.csv",
      [23, 46, 93, "46.585"], [c["reviews"], c["errors"], c["answered"], c["random_errors"]])
check("2.3", "Identical labels in 58 pairs, tied logits in 36", "docs/member3/comparison/primary.csv", [58, 36], [c["same_verdict"], c["raw_logit_ties"]])
FIT = "docs/member4/results/fit_metrics.csv"
check("2.3, Table 1", "58 pairs, 37 documents, 21 photos", FIT, [58, 37, 21],
      [one(FIT, arm="grid", rule="maximum", group=g)["pairs"] for g in ("all", "edited_document", "edited_photo")])
small = [one(FIT, arm=a, rule="maximum", group="region_inclusive_bucket/<1%") for a in ("grid", "mixture")]
check("2.3, Table 1", "38 pairs with regions below 1%, both 50.00%", FIT, [38, "50.00%", "50.00%"], [small[0]["pairs"], *(pct(float(r["balanced_accuracy"])) for r in small)])
EP = "docs/member4/results/fit_epochs.csv"
check("2.3, Table 1", "119 more training pairs covered by native crops", EP, [119],
      [int(one(EP, arm="mixture", epoch="1")["native"]) - int(one(EP, arm="grid", epoch="1")["grid"])])
CAL = {r["method"]: float(r["brier"]) for r in rows("docs/member5/results/comparison.csv")}
check("2.3, Table 1", "Pilot Brier loss: raw, Platt, prevalence", "docs/member5/results/comparison.csv", ["0.25495", "0.25001", "0.25000"],
      [f"{CAL[k]:.5f}" for k in ("maximum", "maximum_platt_oof", "prevalence_oof")])
DET = load("reports/detail_validation.json")["mixed"]
check("2.3, Table 1", "Color consistency before and after JPEG 75", "reports/detail_validation.json", ["93.97%", "50.00%"],
      [pct(DET[k]["binary"]["balanced_accuracy"]) for k in ("original", "jpeg75")])

# ---------------------------------------------------------------- 3. Data
SUB = ["genuine_photo", "genuine_scan", "generated_photo", "generated_document", "edited_photo", "edited_document"]
SPL = {r["subtype"]: r for r in rows(EV + "split_counts.csv")}
SPLIT = {"train": [2155, 641, 953, 372, 684, 348, 5153], "validation": [439, 136, 198, 73, 123, 73, 1042],
         "internal": [438, 133, 115, 76, 207, 72, 1041], "fresh": [200, 0, 200, 0, 0, 0, 400]}
for col, rep in SPLIT.items():
    v = [int(SPL[s][col]) for s in SUB]
    check("3, Table 2", f"Records by subtype, {NAME.get(col, col).lower()}", EV + "split_counts.csv", rep, [*v, sum(v)])
SRC = EV + "data_sources.csv"


def images(**where):
    return sum(int(r["images"]) for r in rows(SRC, **where))


check("3.1", "Private inventory: train, validation, internal test", SRC, ["4,226", 856, "1,041"], [num(images(part="private inventory", split=s)) for s in ("train", "val", "test")])
check("3.1", "Candidates in the private inventory", "docs/DETAIL_MODEL_CARD.md", ["8,533"], code("docs/DETAIL_MODEL_CARD.md", r"archive's ([\d,]+) entries"))
check("3.1", "CLIC and HDR+ additions, train and validation", SRC, [193, 58, 734, 128], [images(part=p, split=s) for p in ("mobile", "camera") for s in ("train", "val")])
check("3.1", "Total internal records, scenes rendered twice", SRC, ["7,236", 118], [num(images()), int(one(EV + "external_selection.csv", item="training scenes with two renderings")["count"])])
FMT = EV + "image_formats.csv"


def fmt(source, f, y, key="n", cohort="internal"):
    return int(one(FMT, cohort=cohort, source=source, format=f, label=y)[key])


check("6.10", "Internal file formats: AI PNG, genuine total, JPEG, PNG", FMT, [470, 571, 402, 169], [fmt("all", "PNG", "1"), fmt("all", "JPEG", "0") + fmt("all", "PNG", "0"), fmt("all", "JPEG", "0"), fmt("all", "PNG", "0")])
check("6.10", "Semi-Truths pairs with a JPEG original and a PNG edit", FMT, [171, 171], [fmt("semi-truths/Semi-Truths", "JPEG", "0"), fmt("semi-truths/Semi-Truths", "PNG", "1")])
g, a = fmt("all", "PNG", "0", "correct"), fmt("all", "PNG", "1", "correct")
check("6.10, Table 13", "Within internal PNG files", FMT, ["167/169", "467/470", "99.09%"], [f"{g}/169", f"{a}/470", pct((g / 169 + a / 470) / 2)])
check("3.1", "Internal test: 115 generated photos, 76 generated documents from one source each", FMT, [115, 76], [fmt("OwensLab/CommunityForensics-Small", "PNG", "1"), fmt("34data/nano-receipts", "PNG", "1")])
check("3.2", "Internal groups and edit pairs", EV + "group_intervals.csv, by_pairs.csv", [762, 279],
      [one(EV + "group_intervals.csv", cohort="internal", metric="accuracy")["groups"], one(EV + "by_pairs.csv", cohort="internal", stratum="all pairs")["pairs"]])
check("3.2", "Hamming distance limit", "scripts/check_screen.py", [4], code("scripts/check_screen.py", r"bit_count\(\) <= (\d+)"))
LIN = load(EV + "lineage.json")
SEL = {r["item"]: int(r["count"]) for r in rows(EV + "external_selection.csv")}
check("3.3", "External candidates, exclusions and final pairs", EV + "external_selection.csv", [245, 123, 122, 43, 2, 37, 8, 200, 86, 114],
      [SEL["candidate pairs"], SEL["candidate DALL-E 3"], SEL["candidate Midjourney v5"], SEL["removed by scope"], SEL["removed by near match"],
       SEL["candidate DALL-E 3"] - SEL["final DALL-E 3"], SEL["candidate Midjourney v5"] - SEL["final Midjourney v5"],
       SEL["candidate pairs"] - SEL["removed by scope"] - SEL["removed by near match"], SEL["final DALL-E 3"], SEL["final Midjourney v5"]])
check("3.3", "All external files are PNG", FMT, [400], [fmt("all", "PNG", "0", cohort="fresh") + fmt("all", "PNG", "1", cohort="fresh")])

# ---------------------------------------------------------------- 4-5. Model and training
PRE = "src/preprocessing.py"
check("4.1", "Limits: 20 MB, 25 million pixels, 224 and 560 pixel sizes, 128 pixel minimum", f"{PRE}, src/patch_extraction.py, src/decision_policy.py", ["20_000_000", "25_000_000", 224, 560, 128],
      [*code(PRE, r"MAX_BYTES = ([\d_]+)"), *code(PRE, r"MAX_PIXELS = ([\d_]+)"), *code(PRE, r"VIEW_SIZE = (\d+)"), *code("src/patch_extraction.py", r"MAX_LOCAL_SIDE = (\d+)"), *code("src/decision_policy.py", r"MIN_SHORT_SIDE = (\d+)")])
check("4.2", "147 native features = 20 + 8 + 3 × 38 + 5", "models/screen/policy.json", [147], [POLICY["preprocessing"]["native_features"]])
check("3.2", "Pilot training images, and matches with either test set", EV + "lineage.json", [550, 0, 0], [LIN["pilot_train_ids"], LIN["pilot_hash_matches_test"], LIN["pilot_hash_matches_external"]])
TR = "scripts/train_screen.py"
check("4.2, 5.1", "Head and optimizer: scale 0.05, clip 6, units 128 and 48, dropout 0.1, rate 0.003, decay 0.001, batch 128, patience 5", TR, [".05", "6", "128", ".1", "48", ".003", ".001", "128", "5"],
      [*code(TR, r"embedding \* (\.05)"), *code(TR, r"clamp\(-6\., (\d)\.\)"), *code(TR, r"len\(self\.center\), (\d+)\)"), *code(TR, r"Dropout\((\.\d)\)"), *code(TR, r"nn\.Linear\(128, (\d+)\)"), *code(TR, r"lr=(\.\d+), weight_decay=(\.\d+)"), *code(TR, r"\.split\((128)\)"), *code(TR, r"epoch\+1-selected >= (\d)")])
CUR = rows(EV + "training_curve.csv")
KEYS = ["original_raw_BA", "jpeg75_raw_BA", "half_size_raw_BA", "webp85_raw_BA"]
best = max(CUR, key=lambda r: (.5 * float(r[KEYS[0]]) + .5 * sum(float(r[k]) for k in KEYS) / 4, -float(r["raw_brier"])))
check("5.1", "Selected epoch, last epoch, seed", EV + "training_curve.csv, models/screen/policy.json", [16, 21, 42], [best["epoch"], CUR[-1]["epoch"], META["seed"]])
SUM = load(EV + "calibration_summary.json")
check("5.2", "Validation records, groups and out-of-fold Brier losses", EV + "calibration_summary.json", ["4,168", 725, "0.10481", "0.10560", "0.24734"],
      [num(SUM["images"]), SUM["groups"], *(f"{SUM['brier'][k]:.5f}" for k in ("platt_oof", "raw", "prevalence_oof"))])
check("5.2, Eq. 2", "Calibration coefficients", "models/screen/policy.json", ["0.82512926", "0.22858663"], [f"{META['calibrator_a']:.8f}", f"{-META['calibrator_b']:.8f}"])
check("5.2, Table 3", "Binary, research and demo cutoffs", "models/screen/policy.json, reports/evaluation.json", [0.5, 0.07, 0.96, 0.15, 0.8],
      [POLICY["binary_threshold"], POLICY["thresholds"]["pass"], POLICY["thresholds"]["flag"], EVAL["demo_thresholds"]["pass_score"], EVAL["demo_thresholds"]["flag_score"]])
VAL = rows(EV + "validation_robustness.csv")
check("5.2", "Validation limits hold: at most 10% AI passes and 1% genuine flags", EV + "validation_robustness.csv", [True, True],
      [all(int(r["pass"]) <= .1 * int(r["n"]) for r in VAL if not r["subtype"].startswith("genuine")), all(int(r["flag"]) <= .01 * int(r["n"]) for r in VAL if r["subtype"].startswith("genuine"))])

SF = "scripts/screen_features.py"
check("4.2", "Embedding size and standard deviation floor", TR, ["1024", "1e-5"], [*code(TR, r"nn\.Linear\((1024), 1, bias=False\)"), *code(TR, r"clamp_min\((1e-5)\)")])
check("5.1", "Epoch limit, weight of originals, HDR+ and WebP qualities", f"{TR}, {SF}", [25, 3, "85, 90, 95, 98", 75, 85, "62.5%"],
      [*code(TR, r'"--epochs", type=int, default=(\d+)'), len(META["conditions"]) - 1, *code(SF, r"quality = \(([\d, ]+)\)\["), *code(SF, r"jpeg_quality=(75)\)"), *code(SF, r'"webp85": \("WEBP", (\d+)\)'), pct(.5 + .5 / 4, 1)])
check("3.2", "64-bit hash (8 × 8) and two excluded camera groups", "scripts/check_screen.py, models/screen/policy.json", ["9, 8", 64, 2], [*code("scripts/check_screen.py", r"resize\(\((9, 8)\)"), 8 * 8, len(META["excluded_groups"])])
check("2.1", "Proposed DRCT-2M images", "docs/FINAL_STRATEGY.md", ["5,000–10,000"], code("docs/FINAL_STRATEGY.md", r"([\d,]+–[\d,]+) DRCT-2M"))
check("2.3, Table 1", "Random draws in the pilot comparison", "docs/member6/BASELINE.md", ["1,000"], code("docs/member6/BASELINE.md", r"Random mean, ([\d,]+) draws"))
check("Abstract", "Internal random expectation, rounded", "reports/evaluation.json", ["3.24"], [f"{K['internal'] * ERR['internal'] / N['internal']:.2f}"])

# ---------------------------------------------------------------- 6.1-6.2
EVS = "reports/evaluation.json"
bi, be = balanced(CON["internal"]), balanced(CON["fresh"])
check("Abstract, 6.1", "Balanced accuracy and the drop in points", EVS, ["98.54%", "45.75%", "52.79"], [pct(bi), pct(be), f"{100 * (bi - be):.2f}"])
check("6.1", "Genuine and fully generated photos only", EV + "by_subtype.csv", ["98.74%"],
      [pct((int(one(EV + "by_subtype.csv", cohort="internal", stratum="genuine_photo")["correct"]) / 438 + int(one(EV + "by_subtype.csv", cohort="internal", stratum="generated_photo")["correct"]) / 115) / 2)])
for co, rep in {"internal": [558, 13, 3, 467, "97.72%", "99.36%", "98.46%", "98.45%", "0.99947", "0.01498"], "fresh": [31, 169, 48, 152, "15.50%", "76.00%", "45.75%", "40.29%", "0.59113", "0.45078"]}.items():
    q, b = CON[co], EVAL[co]["binary"]
    f1 = q["tp"] / (2 * q["tp"] + q["fp"] + q["fn"]) + q["tn"] / (2 * q["tn"] + q["fp"] + q["fn"])
    # 0.591125 is exactly half way, so round half up as in the report.
    check("6.1, 6.5, Table 4", f"{NAME[co]} confusion matrix, recalls, accuracy, macro F1, AUROC, Brier", EVS, rep,
          [q["tn"], q["fp"], q["fn"], q["tp"], pct(q["tn"] / (q["tn"] + q["fp"])), pct(q["tp"] / (q["tp"] + q["fn"])), pct((q["tn"] + q["tp"]) / N[co]), pct(f1), f"{math.floor(b['auroc'] * 1e5 + .5 + 1e-6) / 1e5:.5f}", f"{b['brier']:.5f}"])
T5 = {"genuine_photo": ["427/438", "97.49%", "7.11%", 326, 111, 1], "genuine_scan": ["131/133", "98.50%", "12.46%", 51, 82, 0], "generated_photo": ["115/115", "100.00%", "99.37%", 0, 4, 111],
      "generated_document": ["76/76", "100.00%", "99.99%", 0, 0, 76], "edited_photo": ["206/207", "99.52%", "99.43%", 0, 4, 203], "edited_document": ["70/72", "97.22%", "96.02%", 0, 10, 62]}
for s, rep in T5.items():
    r = one(EV + "by_subtype.csv", cohort="internal", stratum=s)
    check("6.2, Table 5", s.replace("_", " ").capitalize(), EV + "by_subtype.csv", rep,
          [f"{r['correct']}/{r['n']}", pct(int(r["correct"]) / int(r["n"])), pct(float(r["mean_score"])), r["research_pass"], r["research_review"], r["research_flag"]])
for co, rep in {"internal": [377, 193, 1, 0, 18, 452, "1/571", "0.18%", "452/470", "96.17%"], "fresh": [11, 70, 119, 0, 85, 115, "119/200", "59.50%", "115/200", "57.50%"]}.items():
    d = EVAL[co]["research"]["counts_by_true_label"]
    g, a, n0, n1 = d["genuine"], d["ai"], EVAL[co]["research"]["genuine_count"], EVAL[co]["research"]["ai_count"]
    check("6.2, Table 6", f"{NAME[co]} research decisions and rates", EVS, rep, [g["pass"], g["review"], g["flag"], a["pass"], a["review"], a["flag"], f"{g['flag']}/{n0}", pct(g["flag"] / n0), f"{a['flag']}/{n1}", pct(a["flag"] / n1)])
check("6.2", "191 fully generated images, 12 of 13 false flags deferred, 92.31% fewer", EVS, [191, 12, "92.31%"], [115 + 76, 13 - EVAL["internal"]["research"]["false_ai_accusations"], pct(12 / CON["internal"]["fp"])])

# ---------------------------------------------------------------- 6.3
RBE = EV + "review_by_error.csv"
for co, rep in {"internal": [15, 16, "3.2430", "4.63", "0–7", 196, 211], "fresh": [98, 217, "84.0875", "1.17", "75–94", 57, 155]}.items():
    hit = ERR[co] - EVAL[co]["research"]["errors"]
    exact = K[co] * ERR[co] / N[co]
    check("Abstract, 6.3", f"{NAME[co]} errors referred, exact random mean, ratio, random range, correct referrals", EVS, rep, [hit, ERR[co], f"{exact:.4f}", f"{hit / exact:.2f}", random_range(N[co], ERR[co], K[co]), K[co] - hit, K[co]])
T7 = {("internal", "false_flag"): [13, 12, 1, "10.37", "−9.37"], ("internal", "ai_pass"): [3, 3, 0, "2.39", "−2.39"], ("internal", "all_errors"): [16, 15, 1, "12.76", "−11.76"],
      ("fresh", "false_flag"): [169, 50, 119, "103.51", "+15.49"], ("fresh", "ai_pass"): [48, 48, 0, "29.40", "−29.40"], ("fresh", "all_errors"): [217, 98, 119, "132.91", "−13.91"]}
for (co, kind), rep in T7.items():
    r = one(RBE, cohort=co, policy="research", error_type=kind)
    forced, left = int(r["forced"]), int(r["actual_remaining"])
    mean = forced * (N[co] - K[co]) / N[co]
    check("Abstract, 6.3, Table 7", f"{NAME[co]} {kind.replace('_', ' ')}", RBE, rep, [forced, r["errors_referred"], left, f"{mean:.2f}", signed(left - mean)])
GI = EV + "group_intervals.csv"
T8 = [("balanced_accuracy", 100, "98.54 [97.81, 99.20]", "45.75 [41.75, 49.75]"), ("research_review_rate", 100, "20.27 [17.89, 22.63]", "38.75 [34.00, 43.50]"), ("research_selective_error", 100, "0.12 [0.00, 0.37]", "48.57 [44.11, 53.01]"),
      ("research_error_capture", 100, "93.75 [78.57, 100.00]", "45.16 [38.67, 51.29]"), ("delta_false_flags_per_100", 1, "−0.90 [−1.43, −0.43]", "+3.87 [+1.54, +6.16]"), ("delta_ai_passes_per_100", 1, "−0.23 [−0.53, 0.00]", "−7.35 [−8.91, −5.74]"), ("delta_errors_per_100", 1, "−1.13 [−1.71, −0.60]", "−3.48 [−5.66, −1.20]")]
for metric, scale, *rep in T8:
    out = []
    for co in NAME:
        r = one(GI, cohort=co, metric=metric)
        # Nudge exact halves away from zero, as rounded in the report.
        v = [scale * float(r[k]) for k in ("estimate", "lower95", "upper95")]
        v = [x + math.copysign(1e-9, x) for x in v]
        s = [("0.00" if abs(x) < .005 else signed(x)) if scale == 1 else f"{x:.2f}" for x in v]
        out.append(f"{s[0]} [{s[1]}, {s[2]}]")
    check("6.3, Table 8", metric.replace("_", " "), GI, rep, out)
check("6.3", "Bootstrap draws and external pairs", GI, ["10,000", 200], [num(one(GI, cohort="fresh", metric="accuracy")["valid_draws"]), one(GI, cohort="fresh", metric="accuracy")["groups"]])
SIM = load(EV + "slide_simulation.json")["internal"]
check("6.3", "Slide values: simulated mean 3.23 and ratio 4.65", EV + "slide_simulation.json", ["3.23", "4.65", "10,000"], [f"{SIM['simulated_random_mean']:.2f}", f"{SIM['ratio_to_simulated']:.2f}", num(SIM["draws"])])

# ---------------------------------------------------------------- 6.4-6.7
RC = EV + "risk_coverage.csv"
check("6.4", "Errors among the most confident half and quarter", RC, ["0/520", "89/200", "17/100"], [f"{r['errors']}/{r['retained']}" for r in (one(RC, cohort="internal", target_pct="50"), one(RC, cohort="fresh", target_pct="50"), one(RC, cohort="fresh", target_pct="25"))])
check("6.4", "Fixed rule: errors among automatic decisions", EVS, ["1/830", "0.12%", "119/245", "48.57%"], [v for co in NAME for v in (f"{EVAL[co]['research']['errors']}/{N[co] - K[co]}", pct(EVAL[co]["research"]["errors"] / (N[co] - K[co])))])
REL = {co: rows(EV + "reliability.csv", cohort=co) for co in NAME}
check("6.5", "Calibration error over ten bins", EV + "reliability.csv", ["4.28%", "44.97%", 5],
      [*(pct(sum(int(r["n"]) * abs(float(r["mean_score"]) - int(r["actual_ai"]) / int(r["n"])) for r in REL[co]) / N[co]) for co in NAME), sum(int(r["n"]) < 10 for r in REL["internal"])])
check("6.6", "Mean scores: genuine photos internal and external, external generated", EV + "by_subtype.csv", ["7.11%", "81.90%", "77.30%"],
      [pct(float(one(EV + "by_subtype.csv", cohort=co, stratum=s)["mean_score"])) for co, s in (("internal", "genuine_photo"), ("fresh", "genuine_photo"), ("fresh", "generated_photo"))])
top, top_in, band = REL["fresh"][9], REL["internal"][9], one(EV + "by_band.csv", cohort="fresh", stratum="9", label="0")
flags = EVAL["fresh"]["research"]["counts_by_true_label"]
fl = flags["ai"]["flag"] + flags["genuine"]["flag"]
check("6.6", "Top score bin and precision of external flags", EV + "reliability.csv, by_band.csv", ["98.85%", "117/257", "45.53%", 140, 119, 21, "458/460", "115/234", "49.15%"],
      [pct(float(top["mean_score"])), f"{top['actual_ai']}/{top['n']}", pct(int(top["actual_ai"]) / int(top["n"])), band["n"], band["research_flag"], band["research_review"], f"{top_in['actual_ai']}/{top_in['n']}", f"{flags['ai']['flag']}/{fl}", pct(flags["ai"]["flag"] / fl)])
T9 = {("internal", "edited_photo"): [207, 207, 199, 203, 4], ("internal", "edited_document"): [72, 72, 70, 62, 10], ("fresh", "Midjourney v5"): [114, 105, 20, 112, 2], ("fresh", "DALL-E 3"): [86, 14, 6, 3, 83]}
for (co, s), rep in T9.items():
    r = one(EV + "by_pairs.csv", cohort=co, stratum=s)
    d = one(EV + ("by_subtype.csv" if co == "internal" else "by_origin.csv"), cohort=co, stratum=s)
    check("6.7, Table 9", s.replace("_", " "), EV + "by_pairs.csv, by_subtype.csv, by_origin.csv", rep, [r["pairs"], r["ai_higher"], r["both_correct_at_half"], d["research_flag"], d["research_review"]])
al = [one(EV + "by_pairs.csv", cohort=co, stratum="all pairs") for co in NAME]
dal = one(EV + "by_origin.csv", cohort="fresh", stratum="DALL-E 3")
check("6.7", "Pairs ordered correctly by generator", EV + "by_pairs.csv", ["92.11%", "16.28%"], [pct(int(r["ai_higher"]) / int(r["pairs"])) for r in (one(EV + "by_pairs.csv", cohort="fresh", stratum=g) for g in ("Midjourney v5", "DALL-E 3"))])
check("6.7", "All pairs, and DALL-E 3 detections", EV + "by_pairs.csv, by_origin.csv", [279, 269, 119, 200, 26, 38, 48], [al[0]["ai_higher"], al[0]["both_correct_at_half"], al[1]["ai_higher"], al[1]["pairs"], al[1]["both_correct_at_half"], dal["correct"], int(dal["n"]) - int(dal["correct"])])

# ---------------------------------------------------------------- 6.8
VB = {}
for cond in ("original", "half_size", "webp85", "jpeg75"):
    part = [r for r in VAL if r["condition"] == cond]
    ok = {r["subtype"]: round(float(r["binary_recall"]) * int(r["n"])) for r in part}
    size = {r["subtype"]: int(r["n"]) for r in part}
    gen = [s for s in SUB if s.startswith("genuine")]
    oth = [s for s in SUB if s not in gen]
    VB[cond] = dict(ok=ok, size=size, ba=(sum(ok[s] for s in gen) / sum(size[s] for s in gen) + sum(ok[s] for s in oth) / sum(size[s] for s in oth)) / 2,
                    review=sum(int(r["review"]) for r in part), ai_flag=sum(int(r["flag"]) for r in part if r["subtype"] in oth), part={r["subtype"]: r for r in part})
VR = EV + "validation_robustness.csv"
check("6.8", "Validation balanced accuracy under four conditions, largest drop", VR, ["98.94%", "86.29%", "78.30%", "71.49%", "27.45"], [*(pct(VB[k]["ba"]) for k in VB), f"{100 * (VB['original']['ba'] - VB['jpeg75']['ba']):.2f}"])
check("6.8, Figure 6", "Generated and edited documents detected, of 73", VR, [73, 72, 73, 8, 73, 13, 70, 3], [VB[k]["ok"][s] for k in VB for s in ("generated_document", "edited_document")])
ed = VB["jpeg75"]["part"]["edited_document"]
check("6.8", "Recompressed edits passed, reviewed, flagged", VR, [6, 67, 0], [ed["pass"], ed["review"], ed["flag"]])
check("6.8", "Referrals before and after JPEG 75", VR, ["190/1,042", "861/1,042"], [f"{VB[k]['review']}/{sum(VB[k]['size'].values()):,}" for k in ("original", "jpeg75")])
T10 = {("internal", "research"): ["211 (20.27%)", "79.73%", 1, 0, "1/830"], ("internal", "demo_replay"): ["112 (10.76%)", "89.24%", 2, 0, "2/929"], ("fresh", "research"): ["155 (38.75%)", "61.25%", 119, 0, "119/245"], ("fresh", "demo_replay"): ["102 (25.50%)", "74.50%", 149, 7, "156/298"]}
for (co, mode), rep in T10.items():
    r = EVAL[co][mode]
    k, n = r["review_count"], r["total"]
    check("6.8, Table 10", f"{NAME[co]} {mode.replace('_', ' ')}", EVS, rep, [f"{k} ({pct(k / n)})", pct((n - k) / n), r["false_ai_accusations"], r["ai_passed"], f"{r['errors']}/{n - k}"])
R, D = (lambda c: EVAL[c]["research"]), (lambda c: EVAL[c]["demo_replay"])
checked = [m("fresh")["review_count"] + m("fresh")["false_ai_accusations"] + m("fresh")["ai_flagged"] for m in (R, D)]
check("6.8", "Demo differences, AI flags, DALL-E 3 passes, checks if flags are verified", EVS + ", " + EV + "by_origin.csv", [99, 1, 53, 30, 7, 452, 464, 115, 127, 7, 389, 378, 11],
      [R("internal")["review_count"] - D("internal")["review_count"], D("internal")["false_ai_accusations"] - R("internal")["false_ai_accusations"], R("fresh")["review_count"] - D("fresh")["review_count"], D("fresh")["false_ai_accusations"] - R("fresh")["false_ai_accusations"], D("fresh")["ai_passed"],
       R("internal")["ai_flagged"], D("internal")["ai_flagged"], R("fresh")["ai_flagged"], D("fresh")["ai_flagged"], dal["demo_replay_pass"], *checked, checked[0] - checked[1]])

# ---------------------------------------------------------------- 6.9
CMP = load("reports/comparisons.json")
PW, PP, PK = P["whole"], P["patches"], CMP["chroma_peak_only"]
pub = {k: CMP["published"][k]["paired_diagnostics"] for k in ("whole", "patches")}


def pilot(tn, tp, pairs):
    return [f"{tn}/58", f"{tp}/58", pct((tn + tp) / 116), f"{pairs['edited_higher']}/58", pairs["equal"]]


T11 = [("Global RGB", ["14/58", "43/58", "49.14%", "28/58", 0], pilot(58 - int(PW["genuine_flagged"]), int(PW["edits_flagged"]), pub["whole"])),
       ("RGB with local crops", ["2/58", "56/58", "50.00%", "12/58", 36], pilot(58 - int(PP["genuine_flagged"]), int(PP["edits_flagged"]), pub["patches"])),
       ("Peak color inconsistency", ["50/58", "48/58", "84.48%", "50/58", 8], pilot(PK["binary"]["confusion"]["tn"], PK["binary"]["confusion"]["tp"], PK["paired_diagnostics"])),
       ("Color map classifier", ["54/58", "55/58", "93.97%", "57/58", 0], pilot(DET["original"]["binary"]["confusion"]["tn"], DET["original"]["binary"]["confusion"]["tp"], DET["original"]["paired_diagnostics"])),
       ("Color map after JPEG 75", ["58/58", "0/58", "50.00%", "0/58", 58], pilot(DET["jpeg75"]["binary"]["confusion"]["tn"], DET["jpeg75"]["binary"]["confusion"]["tp"], DET["jpeg75"]["paired_diagnostics"]))]
for name, rep, got in T11:
    check("6.9, Table 11", name, "docs/member3/comparison/primary.csv, reports/comparisons.json, reports/detail_validation.json", rep, got)
VC = EV + "view_comparison.csv"
v = {(c, k): one(VC, cohort=c, views=k + "_with_native") for c in NAME for k in ("global", "max")}
T12 = {("internal", "global"): ["98.98%", 8, 3, 174, 1, 0], ("internal", "max"): ["98.54%", 13, 3, 211, 1, 0], ("fresh", "global"): ["43.25%", 161, 66, 167, 101, 8], ("fresh", "max"): ["45.75%", 169, 48, 155, 119, 0]}
for (co, k), rep in T12.items():
    r = v[co, k]
    check("6.9, Table 12", f"{NAME[co]}, {'global view' if k == 'global' else 'all views'}", VC, rep, [f"{float(r['balanced_accuracy_pct']):.2f}%", *(r[x] for x in ("forced_fp", "forced_fn", "referrals", "genuine_flags", "ai_passes"))])
bal = {key: (1 - int(r["forced_fp"]) / (571 if key[0] == "internal" else 200) + 1 - int(r["forced_fn"]) / (470 if key[0] == "internal" else 200)) / 2 for key, r in v.items()}
d = lambda c, k: int(v[c, "max"][k]) - int(v[c, "global"][k])
check("Abstract, 6.9", "Adding crops: internal change, external gain, labels changed, net correct, extra false flags, gap without crops", VC, ["0.44", "2.50", 5, 26, 18, 8, 10, 18, "55.73"],
      [f"{100 * (bal['internal', 'global'] - bal['internal', 'max']):.2f}", f"{100 * (bal['fresh', 'max'] - bal['fresh', 'global']):.2f}", d("internal", "forced_fp") - d("internal", "forced_fn"), d("fresh", "forced_fp") - d("fresh", "forced_fn"),
       -d("fresh", "forced_fn"), d("fresh", "forced_fp"), -d("fresh", "forced_fn") - d("fresh", "forced_fp"), d("fresh", "genuine_flags"), f"{100 * (bal['internal', 'global'] - bal['fresh', 'global']):.2f}"])
KIND = EV + "by_kind.csv"
check("6.9", "Images where a crop raised the score", KIND, [780, 351], [sum(int(r["local_higher"]) for r in rows(KIND, cohort=c)) for c in NAME])

# ---------------------------------------------------------------- 6.10
rec = {c: (CON[c]["tn"] / (CON[c]["tn"] + CON[c]["fp"]), CON[c]["tp"] / (CON[c]["tp"] + CON[c]["fn"])) for c in NAME}
lost = [(rec["internal"][i] - rec["fresh"][i]) / 2 for i in (0, 1)]
check("Abstract, 6.10", "Share of the drop from each class", EVS, ["41.11", "11.68", "77.87%"], [f"{100 * lost[0]:.2f}", f"{100 * lost[1]:.2f}", pct(lost[0] / sum(lost))])
check("6.10, Table 13", "File format alone", FMT, ["85.20%", "50.00%"], [pct((fmt("all", "JPEG", "0") / 571 + fmt("all", "PNG", "1") / 470) / 2), pct((0 / 200 + fmt("all", "PNG", "1", cohort="fresh") / 200) / 2)])
RULE = EV + "jpeg_trace_rule.csv"
for co, rep in {"internal": ["541/571", "470/470", "97.37%"], "fresh": ["0/200", "200/200", "50.00%"]}.items():
    q = {k: int(x) for k, x in one(RULE, cohort=co).items() if k in ("tn", "fp", "fn", "tp")}
    check("Abstract, 6.10, Table 13", f"One inconsistent pixel, {NAME[co].lower()}", RULE, rep, [f"{q['tn']}/{q['tn'] + q['fp']}", f"{q['tp']}/{q['tp'] + q['fn']}", pct(balanced(q))])
AG = one(EV + "jpeg_agreement.csv", cohort="internal")
check("6.10", "Agreement between the pixel rule and FrameCheck", EV + "jpeg_agreement.csv", ["999/1,041"], [f"{AG['matching_labels']}/{int(AG['n']):,}"])


def color_table():
    """Pairs (R - G, B - G) that the lookup table in src/detail.py accepts."""
    red, half, shift = map(int, code("src/detail.py", r"red = \((\d+) \* cr \+ (\d+)\) >> (\d+)"))
    gcb, gcr = map(int, code("src/detail.py", r"green = \(-(\d+) \* cb - (\d+) \* cr"))
    blue, = map(int, code("src/detail.py", r"blue = \((\d+) \* cb"))
    table = set()
    for cb in range(-128, 128):
        for cr in range(-128, 128):
            green = (-gcb * cb - gcr * cr + half) >> shift
            pair = ((red * cr + half) >> shift) - green, ((blue * cb + half) >> shift) - green
            if max(map(abs, pair)) <= 255:
                table.add(pair)
    return table


TABLE = color_table()
T14 = [("Red +1", (1, 0, 0), ["3,856,719", "3,197,269", "82.90%"]), ("Green +1", (0, 1, 0), ["3,856,711", "3,856,711", "100.00%"]),
       ("Blue +1", (0, 0, 1), ["3,856,722", "3,286,752", "85.22%"]), ("All three channels +1", (1, 1, 1), ["3,826,413", "0", "0.00%"])]
for name, (r1, g1, b1), rep in T14:
    eligible = broken = 0
    for x, y in TABLE:
        # Number of green values that keep every channel in 1-254 before and after the change.
        n = max(0, min(254 - g1, 254 - x - r1, 254 - y - b1) - max(1, 1 - x, 1 - y) + 1)
        eligible += n
        broken += n * ((x + r1 - g1, y + b1 - g1) not in TABLE)
    check("6.10, Table 14", name, "src/detail.py", rep, [num(eligible), num(broken), pct(broken / eligible)])

# ---------------------------------------------------------------- 6.11
JR, JS = EV + "jpeg_rescore.csv", EV + "jpeg_subgroups.csv"
T15 = {("internal", "original"): ["98.54%", "0.9995", "377 / 193 / 1", "0 / 18 / 452"], ("internal", "jpeg95"): ["57.01%", "0.6150", "304 / 265 / 2", "177 / 283 / 10"], ("internal", "jpeg75"): ["67.45%", "0.8047", "145 / 425 / 1", "8 / 444 / 18"],
       ("fresh", "original"): ["45.75%", "0.5911", "11 / 70 / 119", "0 / 85 / 115"], ("fresh", "jpeg95"): ["62.50%", "0.9755", "194 / 6 / 0", "42 / 156 / 2"], ("fresh", "jpeg75"): ["72.25%", "0.8904", "39 / 161 / 0", "3 / 196 / 1"]}
FULL = {}
for (co, cond), rep in T15.items():
    r = one(JR, cohort=co, condition=cond)
    n0, n1 = (571, 470) if co == "internal" else (200, 200)
    acts = {p: [int(r[f"{p}_{a}"]) for a in ("pass", "review", "flag")] for p in ("genuine", "ai")}
    if sum(acts["genuine"]) != n0 or sum(acts["ai"]) != n1:
        raise ValueError("Decision counts do not cover every image")
    FULL[co, cond] = (1 - int(r["fp"]) / n0 + int(r["tp"]) / n1) / 2
    check("6.11, Table 15", f"{NAME[co]} {cond}", JR, rep, [pct(FULL[co, cond]), f"{float(r['auroc']):.4f}", *(" / ".join(map(str, acts[p])) for p in ("genuine", "ai"))])
check("6.11", "Images in each condition", EVS, ["1,441"], [num(sum(N.values()))])


def group(cond, name):
    return one(JS, cohort="internal", condition=cond, group=name)


def photos(cond):
    g, a = group(cond, "genuine_photo"), group(cond, "generated_photo")
    return int(g["n"]) - int(g["called_ai"]), int(a["called_ai"]), (1 - int(g["called_ai"]) / int(g["n"]) + int(a["called_ai"]) / int(a["n"])) / 2


for cond, rep in {"original": ["+52.79", "+52.99"], "jpeg95": ["−5.49", "+0.75"], "jpeg75": ["−4.80", "+0.14"]}.items():
    check("6.11, Figure 7", f"Internal minus external, {cond}", f"{JR}, {JS}", rep, [signed(100 * (x - FULL["fresh", cond])) for x in (FULL["internal", cond], photos(cond)[2])])
check("6.11", "Internal photos after JPEG 95 and 75", JS, ["417/438", "36/115", "63.25%", "398/438", "62/115", "72.39%"], [x for k in ("jpeg95", "jpeg75") for x in (f"{photos(k)[0]}/438", f"{photos(k)[1]}/115", pct(photos(k)[2]))])
check("6.11", "Edited documents still detected after JPEG 95 and 75", JS, ["1/72", "0/72"], [f"{group(k, 'edited_document')['called_ai']}/72" for k in ("jpeg95", "jpeg75")])


def moved(co, cond, y, before, after):
    return sum(int(r["n"]) for r in rows(EV + "jpeg_transitions.csv", cohort=co, condition=cond, label=y, original=before, after=after))


e95, e75 = (one(JR, cohort="fresh", condition=k) for k in ("jpeg95", "jpeg75"))
check("6.11", "JPEG 95: genuine flags that passed or went to review, AI passes that had been flags", EV + "jpeg_transitions.csv", [114, 5, 172, 177], [moved("fresh", "jpeg95", "0", "flag", "pass"), moved("fresh", "jpeg95", "0", "flag", "review"), moved("internal", "jpeg95", "1", "flag", "pass"), one(JR, cohort="internal", condition="jpeg95")["ai_pass"]])
check("6.11", "External generated photos detected and passed at JPEG 95", JR, ["51/200", 42], [f"{e95['tp']}/200", e95["ai_pass"]])
k75 = int(e75["genuine_review"]) + int(e75["ai_review"])
check("6.11", "External referrals and AI flags at JPEG 75", JR, ["357/400", "89.25%", 1], [f"{k75}/400", pct(k75 / 400), e75["ai_flag"]])

# ---------------------------------------------------------------- 7
sc, ph = one(EV + "by_subtype.csv", cohort="internal", stratum="genuine_scan"), one(EV + "by_subtype.csv", cohort="internal", stratum="genuine_photo")
check("7.1", "Referrals per deferred error, scans and photos referred", EV + "by_subtype.csv", ["14", "82/133", "111/438"], [f"{K['internal'] / 15:.0f}", f"{sc['research_review']}/{sc['n']}", f"{ph['research_review']}/{ph['n']}"])
check("7.1", "Scans by source: AIForge-Doc-v2 referred, FUNSD passed", EV + "by_origin.csv", [82, 17], [one(EV + "by_origin.csv", cohort="internal", stratum="Scam-AI/AIForge-Doc-v2", label="0")["research_review"], one(EV + "by_origin.csv", cohort="internal", stratum="FUNSD")["research_pass"]])
check("7.1", "Genuine images passed automatically", EVS, ["5.50%", "66.02%"], [pct(R(c)["counts_by_true_label"]["genuine"]["pass"] / R(c)["genuine_count"]) for c in ("fresh", "internal")])
check("7.1", "Wilson intervals for 1/438 and 0/133", EVS, ["0.04", "1.28", "0", "2.81"], [f"{100 * wilson(1, 438)[0]:.2f}", f"{100 * wilson(1, 438)[1]:.2f}", f"{100 * wilson(0, 133)[0]:.0f}", f"{100 * wilson(0, 133)[1]:.2f}"])
ff, ap = 119 - 169 * 245 / 400, 48 * 245 / 400
check("7.1", "Cost comparison: 15.4875r − 29.40, break-even, extra cost at r = 2", "Arithmetic from Table 7", ["15.4875", "29.40", "1.90", "1.58"], [f"{ff:.4f}", f"{ap:.2f}", f"{ap / ff:.2f}", f"{2 * ff - ap + 1e-9:.2f}"])
check("7.1", "Photos staff would check: policy and random referral", "Arithmetic from Tables 4 and 6", [234, 389, "351.61"], [fl, K["fresh"] + fl, f"{K['fresh'] + (400 - K['fresh']) * (CON['fresh']['fp'] + CON['fresh']['tp']) / 400:.2f}"])
o = BENCH["conditions"]["original"]
check("7.2", "Model size, latency, memory and setup", "reports/benchmark.json", ["6.21", "52.37", "206.03", "313.39", 20, 120, 4, True],
      [f"{BENCH['size_bytes'] / 1e6:.2f}", f"{o['p50_ms']:.2f}", f"{o['p95_ms']:.2f}", f"{o['peak_process_bytes'] / 1e6:.2f}", BENCH["warmup"], o["measured"], BENCH["threads"], "155H" in BENCH["cpu"]])
AF, AD = EV + "ablation_fits.csv", EV + "ablation_differences.csv"


def fits(version, test):
    """Balanced accuracy per seed, then pooled genuine and AI recall."""
    part = rows(AF, version=version, test=test)
    scores = [50 * (int(r["genuine_correct"]) / int(r["genuine"]) + int(r["ai_correct"]) / int(r["ai"])) for r in part]
    return scores, *(sum(int(r[k + "_correct"]) for r in part) / sum(int(r[k]) for r in part) for k in ("genuine", "ai"))


T16 = {"A": ["68.78 (0.23)", "70.30 (0.27)"], "B": ["67.48 (0.27)", "78.40 (0.89)"], "C": ["98.29 (0.60)", "41.95 (3.13)"], "D": ["98.31 (0.27)", "45.60 (2.97)"]}
for version, rep in T16.items():
    check("7.3, Table 16", f"Version {version}, mean (standard deviation) over five seeds", AF, rep, [f"{fmean(b):.2f} ({stdev(b):.2f})" for b in (fits(version, t)[0] for t in ("internal", "external"))])
for (x, y), rep in {("B", "A"): ["−1.31 [−3.35, 0.69]", "+8.10 [+3.40, +12.85]"], ("C", "A"): ["+29.50 [+27.30, +31.70]", "−28.35 [−34.70, −22.10]"], ("D", "B"): ["+30.83 [+28.50, +33.12]", "−32.80 [−38.05, −27.55]"]}.items():
    out = []
    for t in ("internal", "external"):
        r = one(AD, comparison=f"{x} - {y}", test=t)
        mean = fmean(fits(x, t)[0]) - fmean(fits(y, t)[0])
        if abs(mean - float(r["difference"])) > 1e-4:
            raise ValueError("Saved difference does not match the fits")
        out.append(f"{signed(mean)} [{signed(float(r['lower95']))}, {signed(float(r['upper95']))}]".replace("[−3.35, +0.69]", "[−3.35, 0.69]"))
    check("Abstract, 7.3, 8", f"{x} − {y}, internal and external", AD, rep, out)
check("7.3", "External genuine recall without and with native features, and B's false flags", AF, ["69.80%", "15.70%", "30.20%"], [pct(fits("B", "external")[1]), pct(fits("D", "external")[1]), pct(1 - fits("B", "external")[1])])
check("7.3", "Internal AI recall of B", AF, ["58.00%"], [pct(fits("B", "internal")[2])])
same = [one(AF, version="D", seed="42", test=t) for t in ("internal", "external")]
check("7.3", "Version D with seed 42 repeats the Screen v2 results", f"{AF}, {EVS}", [558, 467, 31, 152, 16],
      [same[0]["genuine_correct"], same[0]["ai_correct"], same[1]["genuine_correct"], same[1]["ai_correct"], same[0]["epoch"]])
if [int(same[i][k]) for i in (0, 1) for k in ("genuine_correct", "ai_correct")] != [CON[c][k] for c in NAME for k in ("tn", "tp")]:
    raise ValueError("Version D with seed 42 does not match evaluation.json")
SPEC = "report_supplement/course/model_spec.md"
check("7, 8", "Planning targets (goals, not results)", SPEC, ["70%", "80%", "1%", "3 MB", "500 ms"],
      [*code(SPEC, r"Genuine submissions automatically passed \| >=(\d+%)"), *code(SPEC, r"Unseen-generator balanced accuracy[^|]+\| >=(\d+%)"),
       *code(SPEC, r"Genuine submissions incorrectly flagged[^|]+\| <=(\d+%)"), *code(SPEC, r"Quantized artifact size \| <=(\d+ MB)"), *code(SPEC, r"End-to-end CPU latency \| <=(\d+ ms)")])


def write_map(results):
    lines = ["# Where each number in the report comes from", "",
             "`check_report_numbers.py` generated this file and checks every row. Paths start at the repository root. The script compares the reported values with the saved evidence. It does not rerun the model.", "",
             "To rerun the model as well, use the scripts described in `analysis/README.md`. They need the private images and score files.", "",
             "| Section | Claim | Reported values | Evidence |", "|---|---|---|---|"]
    lines += [f"| {s} | {c} | {', '.join(r)} | {f'`{src}`' if '/' in src else src} |" for s, c, src, r, _ in results]
    (SUP / "NUMBERS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    wrong = 0
    for section, claim, source, reported, computed in CHECKS:
        same = reported == computed
        wrong += not same
        print("ok  " if same else "DIFF", f"{section:24} {claim}")
        if not same:
            print("      reported", reported, "\n      evidence", computed)
    values = sum(len(c[3]) for c in CHECKS)
    print(f"\n{len(CHECKS) - wrong} of {len(CHECKS)} claims match, covering {values} values.")
    if "--write-map" in sys.argv:
        write_map(CHECKS)
        print("Wrote NUMBERS.md")
    return int(wrong > 0)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
