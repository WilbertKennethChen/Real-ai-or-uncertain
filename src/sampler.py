"""Member 2: reproducible image-first sampling."""

import random
from collections import defaultdict, Counter

from torch.utils.data import Dataset


SEED = 42

SAMPLING_MODES = {
    "reference",
    "source_balanced",
}


class SampledViewDataset(Dataset):

    def __init__(
        self,
        dataset,
        num_samples,
        mode="reference",
        seed=SEED,
    ):
        if mode not in SAMPLING_MODES:
            raise ValueError("Invalid sampling mode")

        if num_samples <= 0:
            raise ValueError("Invalid sampling budget")

        self.dataset = dataset
        self.mode = mode
        self.seed = seed

        # label -> subtype -> source -> image -> view type
        pools = defaultdict(
            lambda: defaultdict(
                lambda: defaultdict(
                    lambda: defaultdict(
                        lambda: defaultdict(list)
                    )
                )
            )
        )

        for index, record in enumerate(dataset.records):
            row = dataset.rows[record["row_index"]]

            label = int(record["label"])
            subtype = row["subtype"]
            source = row["source"]
            image_id = row["image_id"]
            view_type = record["view_type"]

            if not source:
                raise ValueError("Missing source")

            pools[label][subtype][source][image_id][
                view_type
            ].append(index)

        if not pools[0] or not pools[1]:
            raise ValueError("Both labels are required")

        strata_rng = random.Random(seed)
        draw_rng = random.Random(seed + 1)

        labels = [
            i % 2 for i in range(num_samples)
        ]

        strata_rng.shuffle(labels)

        self.indices = []
        self.exposure = []

        for label in labels:

            subtype = strata_rng.choice(
                sorted(pools[label])
            )

            sources = pools[label][subtype]

            if mode == "source_balanced":
                source = draw_rng.choice(sorted(sources))

                image_id = draw_rng.choice(
                    sorted(sources[source])
                )
            else:
                images = [
                    (source, image_id)
                    for source in sorted(sources)
                    for image_id in sorted(sources[source])
                ]

                source, image_id = draw_rng.choice(images)

            views = sources[source][image_id]

            view_type = draw_rng.choice(
                sorted(views)
            )

            index = draw_rng.choice(
                views[view_type]
            )

            self.indices.append(index)

            row = dataset.rows[
                dataset.records[index]["row_index"]
            ]

            self.exposure.append({
                "image_id": image_id,
                "group_id": row["group_id"],
                "label": label,
                "subtype": subtype,
                "source": source,
                "view_type": view_type,
            })

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]

    def exposure_summary(self):
        return {
            "mode": self.mode,
            "seed": self.seed,
            "total_samples": len(self),
            "unique_images": len({
                x["image_id"] for x in self.exposure
            }),
            "unique_groups": len({
                x["group_id"] for x in self.exposure
            }),
            "labels": dict(Counter(
                x["label"] for x in self.exposure
            )),
            "subtypes": dict(Counter(
                x["subtype"] for x in self.exposure
            )),
            "sources": dict(Counter(
                x["source"] for x in self.exposure
            )),
            "view_types": dict(Counter(
                x["view_type"] for x in self.exposure
            )),
        }
