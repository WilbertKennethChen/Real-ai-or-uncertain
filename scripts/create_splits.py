"""Member 2: deterministic grouped dataset splitting."""

import random
import argparse
import pandas as pd

SEED = 42

SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}


def assign_splits(df, seed=SEED):
    df = df.copy()

    assert df["image_id"].is_unique

    accepted = df[
        df["audit_status"] == "accepted"
    ].copy()

    if accepted.empty:
        print("No accepted candidates. Splitting blocked.")
        return df

    if not accepted["training_ready"].astype(
        str
    ).str.lower().eq("true").all():
        raise ValueError("Accepted rows are not training-ready")

    assert accepted["group_id"].ne("").all()

    fixed = {}
    internal_groups = {}

    for gid, group in accepted.groupby("group_id"):
        existing = set(group["split"]) - {"unassigned", ""}

        if len(existing) > 1:
            raise ValueError(f"Group leakage: {gid}")

        if existing:
            split = next(iter(existing))

            if split not in {*SPLIT_RATIOS, "external"}:
                raise ValueError(f"Invalid split: {split}")

            fixed[gid] = split

            if split == "external":
                if not group["split"].eq("external").all():
                    raise ValueError("External group requires review")
                continue

        internal_groups[gid] = group

    if len(internal_groups) < 3:
        raise ValueError("Insufficient internal groups")

    internal = pd.concat(internal_groups.values())
    totals = internal["subtype"].value_counts()

    free = sorted(set(internal_groups) - set(fixed))

    rng = random.Random(seed)
    best = None
    best_score = float("inf")

    for _ in range(256):
        assignment = dict(fixed)

        order = free.copy()
        rng.shuffle(order)

        counts = {
            s: sum(v == s for v in fixed.values())
            for s in SPLIT_RATIOS
        }

        for gid in order:
            split = max(
                SPLIT_RATIOS,
                key=lambda s: (
                    SPLIT_RATIOS[s] * len(internal_groups)
                    - counts[s]
                )
            )

            assignment[gid] = split
            counts[split] += 1

        proposed = internal["group_id"].map(assignment)

        score = 0
        valid = True

        for split, ratio in SPLIT_RATIOS.items():
            subset = internal[proposed == split]

            if set(subset["label"].astype(int)) != {0, 1}:
                valid = False
                break

            actual = subset["subtype"].value_counts()

            for subtype, total in totals.items():
                target = total * ratio
                observed = actual.get(subtype, 0)

                score += (
                    (observed - target) ** 2
                    / max(target, 1)
                )

        if valid and score < best_score:
            best_score = score
            best = assignment

    if best is None:
        raise ValueError(
            "Cannot create three splits containing both labels"
        )

    eligible = df["audit_status"] == "accepted"

    df.loc[eligible, "split"] = (
        df.loc[eligible, "group_id"].map(best)
    )

    assigned = df[eligible]

    assert assigned.groupby("group_id")[
        "split"
    ].nunique().max() == 1

    print("\n=== GROUPED SPLITS ===")
    print(pd.crosstab(
        assigned["subtype"],
        assigned["split"]
    ))

    print("\nSplit counts:")
    print(assigned["split"].value_counts())

    print("Group leakage: 0")

    return df


def self_test():
    rows = []

    for i in range(100):
        for label, subtype in [
            (0, "genuine_photo"),
            (1, "edited_photo")
        ]:
            rows.append({
                "image_id": f"synthetic_{i}_{label}",
                "group_id": f"group_{i}",
                "label": label,
                "subtype": subtype,
                "audit_status": "accepted",
                "training_ready": True,
                "split": "unassigned"
            })

    df = pd.DataFrame(rows)
    result = assign_splits(df)

    assert result["split"].value_counts().to_dict() == {
        "train": 140,
        "val": 30,
        "test": 30
    }

    assert result.groupby("group_id")[
        "split"
    ].nunique().max() == 1

    print("\nSynthetic split test: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
    else:
        df = pd.read_csv(
            "reports/canonical_manifest_draft.csv",
            dtype=str,
            keep_default_na=False
        )

        result = assign_splits(df)

        if not result["audit_status"].eq("accepted").any():
            print("No split file written.")
        else:
            result.to_csv(
                "reports/split_manifest_draft.csv",
                index=False
            )
