from __future__ import annotations

from datasets import load_dataset

from .utils import Sample, to_rgb_pil


def load_medmnist_samples(n: int, seed: int = 0) -> list[Sample]:
    """
    Medical imaging benchmark (realistic utility): chest X-ray pneumonia classification.

    Dataset: mmenendezg/pneumonia_x_ray (public, no custom loader scripts)
    Fields: image, label (int)

    We score exact match on the class id as a string ("0"/"1").
    """
    ds_iter = load_dataset("mmenendezg/pneumonia_x_ray", split="test", streaming=True)

    out: list[Sample] = []
    for i, row in enumerate(ds_iter):
        img = to_rgb_pil(row["image"])
        label = row.get("label")
        gold = str(int(label)) if label is not None else ""
        out.append(
            Sample(
                benchmark="PneumoniaXRay",
                sample_id=f"pneumonia_xray_{i}",
                question="Classify the chest X-ray: output only the class id as an integer (0 or 1).",
                gold=gold,
                images=[img],
                meta={},
            )
        )
        if len(out) >= n:
            break
    return out

