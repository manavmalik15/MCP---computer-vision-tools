from __future__ import annotations

import numpy as np
from datasets import load_dataset

from .utils import Sample, to_rgb_pil


def _mask_to_changed(mask: object) -> bool:
    # mask is usually an image/array. Convert to numpy.
    if hasattr(mask, "convert"):
        # PIL
        m = np.array(mask.convert("L"))
    else:
        m = np.array(mask)
    return bool((m > 0).any())


def load_levir_cd_samples(n: int, seed: int = 0) -> list[Sample]:
    """
    LEVIR-CD+ change detection benchmark on HF.
    Dataset: blanchon/LEVIR_CDPlus
    Fields typically: imageA, imageB, mask

    We reduce to a realistic utility subtask:
    - binary change/no-change classification from the mask.
    """
    ds_iter = load_dataset("blanchon/LEVIR_CDPlus", split="test", streaming=True)

    out: list[Sample] = []
    for i, row in enumerate(ds_iter):
        # Column names can vary; handle common ones
        a = row.get("imageA") or row.get("image_a") or row.get("pre_image") or row.get("A") or row.get("image1")
        b = row.get("imageB") or row.get("image_b") or row.get("post_image") or row.get("B") or row.get("image2")
        mask = row.get("mask") or row.get("label") or row.get("gt_mask")
        if a is None or b is None or mask is None:
            continue

        changed = _mask_to_changed(mask)
        gold = "yes" if changed else "no"
        out.append(
            Sample(
                benchmark="LEVIR-CD+",
                sample_id=f"levir_{i}",
                question="Did something change between image A and image B? Answer only 'yes' or 'no'.",
                gold=gold,
                images=[to_rgb_pil(a), to_rgb_pil(b)],
                meta={},
            )
        )
        if len(out) >= n:
            break
    return out

