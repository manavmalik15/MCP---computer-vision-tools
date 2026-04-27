from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Optional

from PIL import Image


@dataclass(frozen=True)
class Sample:
    benchmark: str
    sample_id: str
    question: str
    gold: str
    images: list[Image.Image]  # 1 or 2 images depending on benchmark
    meta: dict[str, Any]


def to_rgb_pil(img: Any) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    # HF datasets often return dicts/arrays; Image.fromarray can handle numpy arrays
    try:
        return Image.fromarray(img).convert("RGB")
    except Exception:
        # last resort: try .convert if it looks like a PIL wrapper
        return img.convert("RGB")


def take_n(it: Iterable[Any], n: int) -> list[Any]:
    out = []
    for x in it:
        out.append(x)
        if len(out) >= n:
            break
    return out

