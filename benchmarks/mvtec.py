from __future__ import annotations

from datasets import load_dataset

from .utils import Sample, to_rgb_pil


def load_mvtec_samples(n: int, seed: int = 0) -> list[Sample]:
    """
    Industrial anomaly/defect benchmark using RobustAD (PCB defects) hosted on HF.

    Dataset: AmazonScience/RobustAD
    Task: image-level anomaly classification (yes/no).

    Note: This is more "real utility" than a toy and is straightforward to load
    without custom dataset scripts.
    """
    ds_iter = load_dataset("AmazonScience/RobustAD", split="test", streaming=True)

    out: list[Sample] = []
    for i, row in enumerate(ds_iter):
        img = row.get("image") or row.get("img") or row.get("picture")
        label = row.get("label") or row.get("anomaly") or row.get("is_anomaly")
        if img is None or label is None:
            continue

        try:
            gold = "yes" if int(label) == 1 else "no"
        except Exception:
            gold = str(label)

        out.append(
            Sample(
                benchmark="RobustAD_PCB",
                sample_id=f"robustad_pcb_{i}",
                question="Is there an anomaly/defect present? Answer only 'yes' or 'no'.",
                gold=gold,
                images=[to_rgb_pil(img)],
                meta={},
            )
        )
        if len(out) >= n:
            break
    return out

