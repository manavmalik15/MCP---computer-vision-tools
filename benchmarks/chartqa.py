from __future__ import annotations

from datasets import load_dataset

from .utils import Sample, to_rgb_pil


def load_chartqa_samples(n: int, seed: int = 0) -> list[Sample]:
    """
    ChartQA benchmark.
    Dataset: HuggingFaceM4/ChartQA
    Fields (commonly): image, query, label (answer)
    Uses streaming to avoid large downloads.
    """
    ds_iter = load_dataset("HuggingFaceM4/ChartQA", split="val", streaming=True)

    out: list[Sample] = []
    for i, row in enumerate(ds_iter):
        img = to_rgb_pil(row["image"])
        q = row.get("query") or row.get("question") or ""
        gold = row.get("label") or row.get("answer") or ""
        # ChartQA often stores gold as a list of acceptable answers.
        if isinstance(gold, list) and gold:
            gold = gold[0]
        out.append(
            Sample(
                benchmark="ChartQA",
                sample_id=f"chartqa_{i}",
                question=str(q),
                gold=str(gold),
                images=[img],
                meta={},
            )
        )
        if len(out) >= n:
            break
    return out

