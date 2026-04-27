from __future__ import annotations

from typing import Iterator

from datasets import load_dataset

from .utils import Sample, to_rgb_pil


def load_docvqa_samples(n: int, seed: int = 0) -> list[Sample]:
    """
    Public HF subset of DocVQA suitable for quick eval.
    Dataset: nielsr/docvqa_1200_examples
    Fields (commonly): image, query, answers
    """
    ds = load_dataset("nielsr/docvqa_1200_examples", split="train")
    # deterministic slice (avoid random for reproducibility)
    ds = ds.select(range(min(n, len(ds))))

    out: list[Sample] = []
    for i, row in enumerate(ds):
        img = to_rgb_pil(row["image"])
        q = row.get("query") or row.get("question") or ""
        # Some subsets store multilingual queries as a dict; prefer English.
        if isinstance(q, dict):
            q = q.get("en") or next(iter(q.values()), "")
        answers = row.get("answers") or row.get("answer") or []
        gold = answers[0] if isinstance(answers, list) and answers else str(answers)
        out.append(
            Sample(
                benchmark="DocVQA",
                sample_id=f"docvqa_{i}",
                question=str(q),
                gold=str(gold),
                images=[img],
                meta={},
            )
        )
    return out

