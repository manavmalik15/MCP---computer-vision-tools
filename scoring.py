from __future__ import annotations

import re
from typing import Optional

from rapidfuzz.distance import Levenshtein


def normalize_answer(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalize_answer(pred) == normalize_answer(gold) else 0.0


def anls(pred: str, gold: str) -> float:
    """
    Average Normalized Levenshtein Similarity for a single example.
    DocVQA uses ANLS with a threshold at 0.5 in many eval scripts; we keep the raw similarity.
    """
    p = normalize_answer(pred)
    g = normalize_answer(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    dist = Levenshtein.distance(p, g)
    nl = dist / max(len(p), len(g))
    return max(0.0, 1.0 - nl)


def extract_first_number(s: str) -> Optional[float]:
    m = re.search(r"(-?\d+(?:\.\d+)?)", s.replace(",", ""))
    return float(m.group(1)) if m else None


def numeric_within_tol(pred: str, gold: str, tol: float = 1e-3) -> float:
    pn = extract_first_number(pred)
    gn = extract_first_number(gold)
    if pn is None or gn is None:
        return 0.0
    return 1.0 if abs(pn - gn) <= tol else 0.0

