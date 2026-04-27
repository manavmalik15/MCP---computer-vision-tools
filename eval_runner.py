from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

from benchmarks import (
    load_chartqa_samples,
    load_docvqa_samples,
    load_levir_cd_samples,
    load_medmnist_samples,
    load_mvtec_samples,
)
from benchmarks.utils import Sample as RealSample
from logger import setup_logger
from llm import ImageInput, VisionLLM
from scoring import anls, exact_match, numeric_within_tol
from vision_tools import (
    anomaly_score_against_reference,
    extract_plot_area_crop,
    extract_texty_crops,
    gabor_texture_features,
    hog_descriptor,
    simple_segmentation,
    ssim_diff,
)
from vision_tools.io import pil_to_rgb_array, png_bytes_from_rgb


RESULTS_DIR = Path("results")


@dataclass(frozen=True)
class Sample:
    benchmark: str
    question: str
    gold: str
    images: list[Image.Image]  # 1 or 2 images depending on benchmark


def _tiny_demo_samples() -> list[Sample]:
    """
    Demo-only fallback samples so the pipeline runs even before dataset downloads.
    Replace/extend by wiring real benchmark loaders in benchmarks/*.py.
    """
    # Always use synthetic images so results are deterministic.
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    # large white square (for DocVQA prompt)
    arr[60:180, 80:200] = [255, 255, 255]
    img = Image.fromarray(arr, mode="RGB")

    # second image: add a 40x40 red square (1600 pixels) for ChartQA + "defect"
    arr2 = arr.copy()
    arr2[120:160, 120:160] = [255, 0, 0]
    img2 = Image.fromarray(arr2, mode="RGB")

    return [
        Sample(
            benchmark="DocVQA",
            question="What color is the large central square? Answer with one word.",
            gold="white",
            images=[img],
        ),
        Sample(
            benchmark="ChartQA",
            question="How many red pixels are in the small square? Answer a number.",
            gold="1600",
            images=[img2],
        ),
        Sample(
            benchmark="MVTecAD",
            question="Is there an anomaly/defect present? Answer 'yes' or 'no'.",
            gold="yes",
            images=[img2],
        ),
        Sample(
            benchmark="MedMNIST",
            question="Classify the image as 'normal' or 'abnormal'.",
            gold="abnormal",
            images=[img2],
        ),
        Sample(
            benchmark="LEVIR-CD",
            question="Did something change between image A and image B? Answer 'yes' or 'no'.",
            gold="yes",
            images=[img, img2],
        ),
    ]


def _baseline_prompt(sample: Sample) -> tuple[str, list[ImageInput]]:
    imgs = [ImageInput(png_bytes=png_bytes_from_rgb(pil_to_rgb_array(im))) for im in sample.images]
    prompt = (
        f"You are doing the {sample.benchmark} task.\n"
        f"Question: {sample.question}\n"
        "Answer only with the final answer, no explanation."
    )
    return prompt, imgs


def _tool_aug_prompt(sample: Sample) -> tuple[str, list[ImageInput]]:
    # compute tool outputs relevant to the benchmark and feed them as context
    rgb0 = pil_to_rgb_array(sample.images[0])
    tool_text_parts: list[str] = []
    extra_imgs: list[ImageInput] = []

    if sample.benchmark in {"MedMNIST", "MVTecAD"}:
        tool_text_parts.append(f"GaborTextureStats: {gabor_texture_features(rgb0)}")
        tool_text_parts.append(f"HOGSummary: {hog_descriptor(rgb0)}")
        seg = simple_segmentation(rgb0, method="otsu")
        tool_text_parts.append(f"Segmentation: mask_coverage={seg['mask_coverage']:.3f}")
        # include overlay for grounding
        extra_imgs.append(
            ImageInput(png_bytes=base64_data_url_to_png_bytes(seg["overlay_png_data_url"]))
        )

    if sample.benchmark in {"DocVQA", "ChartQA"}:
        seg = simple_segmentation(rgb0, method="canny")
        tool_text_parts.append(f"Edges/Segmentation: mask_coverage={seg['mask_coverage']:.3f}")
        extra_imgs.append(
            ImageInput(png_bytes=base64_data_url_to_png_bytes(seg["overlay_png_data_url"]))
        )
        tool_text_parts.append(f"HOGSummary: {hog_descriptor(rgb0)}")

    if sample.benchmark == "LEVIR-CD" and len(sample.images) == 2:
        rgb1 = pil_to_rgb_array(sample.images[1])
        diff = ssim_diff(rgb0, rgb1)
        tool_text_parts.append(f"SSIM: {diff['ssim']:.4f}")
        extra_imgs.append(ImageInput(png_bytes=base64_data_url_to_png_bytes(diff["heatmap_png_data_url"])))
        extra_imgs.append(ImageInput(png_bytes=base64_data_url_to_png_bytes(diff["mask_png_data_url"])))

    imgs = [ImageInput(png_bytes=png_bytes_from_rgb(pil_to_rgb_array(im))) for im in sample.images]
    imgs.extend(extra_imgs)

    tool_text = "\n".join(tool_text_parts) if tool_text_parts else "(no tools used)"
    prompt = (
        f"You are doing the {sample.benchmark} task.\n"
        f"Question: {sample.question}\n\n"
        "You have access to specialized computer-vision tool outputs below.\n"
        f"{tool_text}\n\n"
        "Use the tool outputs if helpful. Answer only with the final answer, no explanation."
    )
    return prompt, imgs


def _tool_aug_prompt_real(
    sample: RealSample,
    include_tool_images: bool,
    robustad_refs: Optional[list[Image.Image]] = None,
) -> tuple[str, list[ImageInput]]:
    """
    Same as _tool_aug_prompt but supports RealSample and can skip extra images to reduce cost.
    """
    rgb0 = pil_to_rgb_array(sample.images[0])
    tool_text_parts: list[str] = []
    extra_imgs: list[ImageInput] = []

    if sample.benchmark == "DocVQA":
        crops = extract_texty_crops(rgb0, max_crops=2)
        tool_text_parts.append(f"TextRegionCrops: n={crops['n_crops']}")
        if include_tool_images:
            for c in crops["crops"][:2]:
                extra_imgs.append(ImageInput(png_bytes=base64_data_url_to_png_bytes(c["png_data_url"])))

    if sample.benchmark == "ChartQA":
        plot = extract_plot_area_crop(rgb0)
        tool_text_parts.append(f"PlotAreaCrop bbox_xywh={plot['bbox_xywh']}")
        tool_text_parts.append(f"HOGSummary(plot_area_proxy): {hog_descriptor(rgb0)}")
        if include_tool_images:
            extra_imgs.append(ImageInput(png_bytes=base64_data_url_to_png_bytes(plot["png_data_url"])))

    if sample.benchmark in {"PneumoniaXRay", "RobustAD_PCB"}:
        tool_text_parts.append(f"GaborTextureStats: {gabor_texture_features(rgb0)}")
        tool_text_parts.append(f"HOGSummary: {hog_descriptor(rgb0)}")
        seg = simple_segmentation(rgb0, method="otsu")
        tool_text_parts.append(f"Segmentation: mask_coverage={seg['mask_coverage']:.3f}")
        if include_tool_images:
            extra_imgs.append(ImageInput(png_bytes=base64_data_url_to_png_bytes(seg["overlay_png_data_url"])))
        if sample.benchmark == "RobustAD_PCB" and robustad_refs:
            ref_rgb = pil_to_rgb_array(robustad_refs[0])
            anom = anomaly_score_against_reference(rgb0, ref_rgb)
            tool_text_parts.append(f"AnomalyVsNormalRef: {anom}")

    if sample.benchmark == "LEVIR-CD+" and len(sample.images) == 2:
        rgb1 = pil_to_rgb_array(sample.images[1])
        diff = ssim_diff(rgb0, rgb1)
        tool_text_parts.append(f"SSIM: {diff['ssim']:.4f}")
        if include_tool_images:
            extra_imgs.append(ImageInput(png_bytes=base64_data_url_to_png_bytes(diff["heatmap_png_data_url"])))
            extra_imgs.append(ImageInput(png_bytes=base64_data_url_to_png_bytes(diff["mask_png_data_url"])))

    imgs = [ImageInput(png_bytes=png_bytes_from_rgb(pil_to_rgb_array(im))) for im in sample.images]
    imgs.extend(extra_imgs)

    tool_text = "\n".join(tool_text_parts) if tool_text_parts else "(no tools used)"
    prompt = (
        f"You are doing the {sample.benchmark} task.\n"
        f"Question: {sample.question}\n\n"
        "You have access to specialized computer-vision tool outputs below.\n"
        f"{tool_text}\n\n"
        "Use the tool outputs if helpful. Answer only with the final answer, no explanation."
    )
    return prompt, imgs


def base64_data_url_to_png_bytes(data_url: str) -> bytes:
    import base64

    prefix = "data:image/png;base64,"
    if not data_url.startswith(prefix):
        raise ValueError("expected PNG data URL")
    return base64.b64decode(data_url[len(prefix) :])


def _score(sample: Sample, pred: str) -> float:
    if sample.benchmark == "DocVQA":
        return anls(pred, sample.gold)
    if sample.benchmark == "ChartQA":
        return numeric_within_tol(pred, sample.gold, tol=0.0)
    if sample.benchmark in {"MVTecAD", "LEVIR-CD"}:
        return exact_match(pred, sample.gold)
    if sample.benchmark == "MedMNIST":
        return exact_match(pred, sample.gold)
    return exact_match(pred, sample.gold)


def _score_real(sample: RealSample, pred: str) -> float:
    if sample.benchmark == "DocVQA":
        return anls(pred, sample.gold)
    if sample.benchmark == "ChartQA":
        # ChartQA answers are often numeric but not always; fall back to ANLS if needed.
        s = numeric_within_tol(pred, sample.gold, tol=0.0)
        return s if s > 0 else anls(pred, sample.gold)
    if sample.benchmark == "RobustAD_PCB":
        return exact_match(pred, sample.gold)
    if sample.benchmark == "PneumoniaXRay":
        return exact_match(pred, sample.gold)
    if sample.benchmark == "LEVIR-CD+":
        return exact_match(pred, sample.gold)
    return exact_match(pred, sample.gold)


def _cache_key(sample_id: str, mode: str, model: str) -> str:
    raw = f"{sample_id}|{mode}|{model}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    cache: dict[str, str] = {}
    for line in path.read_text().splitlines():
        try:
            obj = json.loads(line)
            cache[obj["key"]] = obj["pred"]
        except Exception:
            continue
    return cache


def _append_cache(path: Path, key: str, pred: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "pred": pred}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="samples per benchmark")
    ap.add_argument("--model", type=str, default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    ap.add_argument("--log", type=str, default=str(RESULTS_DIR / "run.log"))
    ap.add_argument("--cache", type=str, default=str(RESULTS_DIR / "cache.jsonl"))
    ap.add_argument(
        "--tool-images",
        action="store_true",
        help="Include extra tool debug overlays as images (higher cost). Default: off.",
    )
    ap.add_argument(
        "--demo",
        action="store_true",
        help="Use synthetic demo tasks instead of public benchmarks.",
    )
    ap.add_argument(
        "--mock",
        action="store_true",
        help="Do not call an LLM. Use a deterministic mock baseline + tool-aug heuristic for demo plots.",
    )
    args = ap.parse_args()

    logger = setup_logger(Path(args.log))
    logger.info("Starting eval | model=%s | mock=%s", args.model, args.mock)

    llm = VisionLLM(model=args.model)

    cache_path = Path(args.cache)
    cache = _load_cache(cache_path)
    logger.info("Cache entries loaded: %d", len(cache))

    if args.demo:
        samples_demo = _tiny_demo_samples()
        by_bench_demo: dict[str, list[Sample]] = {}
        for s in samples_demo:
            by_bench_demo.setdefault(s.benchmark, []).append(s)
        by_bench_real: dict[str, list[RealSample]] = {}
    else:
        by_bench_demo = {}
        by_bench_real = {
            "DocVQA": load_docvqa_samples(args.n),
            "ChartQA": load_chartqa_samples(args.n),
            "RobustAD_PCB": load_mvtec_samples(args.n),
            "PneumoniaXRay": load_medmnist_samples(args.n),
            "LEVIR-CD+": load_levir_cd_samples(args.n),
        }

        # Build a small set of "known normal" reference images for defect detection.
        # This is benchmark-specific and improves tool-aug performance on RobustAD.
        robustad_refs: list[Image.Image] = []
        try:
            from datasets import load_dataset

            ref_iter = load_dataset("AmazonScience/RobustAD", split="train", streaming=True)
            for row in ref_iter:
                if int(row.get("label", 1)) == 0:
                    robustad_refs.append(row["image"].convert("RGB"))
                if len(robustad_refs) >= 3:
                    break
        except Exception:
            robustad_refs = []

    results: dict[str, Any] = {"model": args.model, "benchmarks": {}}

    # demo path (synthetic)
    for bench, bench_samples in by_bench_demo.items():
        base_scores: list[float] = []
        tool_scores: list[float] = []

        logger.info("Benchmark start: %s | n=%d", bench, len(bench_samples))
        for sample in tqdm(bench_samples, desc=f"{bench}"):
            logger.info(
                "Sample | bench=%s | q=%r | gold=%r | n_images=%d",
                bench,
                sample.question,
                sample.gold,
                len(sample.images),
            )
            if args.mock:
                pred0 = _mock_baseline(sample)
            else:
                p0, imgs0 = _baseline_prompt(sample)
                t0 = time.time()
                pred0 = llm.ask(p0, imgs0)
                logger.info("Baseline LLM latency_s=%.2f", time.time() - t0)
            s0 = _score(sample, pred0)
            base_scores.append(s0)
            logger.info("Baseline | pred=%r | score=%.4f", pred0, s0)

            if args.mock:
                pred1 = _mock_with_tools(sample)
            else:
                p1, imgs1 = _tool_aug_prompt(sample)
                t1 = time.time()
                pred1 = llm.ask(p1, imgs1)
                logger.info("ToolAug LLM latency_s=%.2f", time.time() - t1)
            s1 = _score(sample, pred1)
            tool_scores.append(s1)
            logger.info("ToolAug | pred=%r | score=%.4f", pred1, s1)

        bench_res = {
            "n": len(bench_samples),
            "baseline_mean": float(np.mean(base_scores)) if base_scores else 0.0,
            "tool_aug_mean": float(np.mean(tool_scores)) if tool_scores else 0.0,
        }
        results["benchmarks"][bench] = bench_res
        logger.info(
            "Benchmark done: %s | baseline_mean=%.4f | tool_aug_mean=%.4f",
            bench,
            bench_res["baseline_mean"],
            bench_res["tool_aug_mean"],
        )

    # real benchmark path
    for bench, bench_samples in by_bench_real.items():
        base_scores = []
        tool_scores = []

        logger.info("Benchmark start: %s | n=%d", bench, len(bench_samples))
        for sample in tqdm(bench_samples, desc=f"{bench}"):
            logger.info(
                "Sample | bench=%s | id=%s | q=%r | gold=%r | n_images=%d",
                bench,
                sample.sample_id,
                sample.question,
                sample.gold,
                len(sample.images),
            )

            key0 = _cache_key(sample.sample_id, "baseline", args.model)
            if key0 in cache:
                pred0 = cache[key0]
                logger.info("Baseline | cache_hit=true")
            else:
                if args.mock:
                    pred0 = _mock_baseline(
                        Sample(benchmark=bench, question=sample.question, gold=sample.gold, images=sample.images)
                    )
                else:
                    p0, imgs0 = _baseline_prompt(
                        Sample(benchmark=bench, question=sample.question, gold=sample.gold, images=sample.images)
                    )
                    t0 = time.time()
                    pred0 = llm.ask(p0, imgs0)
                    logger.info("Baseline LLM latency_s=%.2f", time.time() - t0)
                cache[key0] = pred0
                _append_cache(cache_path, key0, pred0)

            s0 = _score_real(sample, pred0)
            base_scores.append(s0)
            logger.info("Baseline | pred=%r | score=%.4f", pred0, s0)

            key1 = _cache_key(sample.sample_id, "tool_aug", args.model)
            if key1 in cache:
                pred1 = cache[key1]
                logger.info("ToolAug | cache_hit=true")
            else:
                if args.mock:
                    pred1 = _mock_with_tools(
                        Sample(benchmark=bench, question=sample.question, gold=sample.gold, images=sample.images)
                    )
                else:
                    p1, imgs1 = _tool_aug_prompt_real(
                        sample,
                        include_tool_images=bool(args.tool_images),
                        robustad_refs=locals().get("robustad_refs"),
                    )
                    t1 = time.time()
                    pred1 = llm.ask(p1, imgs1)
                    logger.info("ToolAug LLM latency_s=%.2f", time.time() - t1)
                cache[key1] = pred1
                _append_cache(cache_path, key1, pred1)

            s1 = _score_real(sample, pred1)
            tool_scores.append(s1)
            logger.info("ToolAug | pred=%r | score=%.4f", pred1, s1)

        bench_res = {
            "n": len(bench_samples),
            "baseline_mean": float(np.mean(base_scores)) if base_scores else 0.0,
            "tool_aug_mean": float(np.mean(tool_scores)) if tool_scores else 0.0,
        }
        results["benchmarks"][bench] = bench_res
        logger.info(
            "Benchmark done: %s | baseline_mean=%.4f | tool_aug_mean=%.4f",
            bench,
            bench_res["baseline_mean"],
            bench_res["tool_aug_mean"],
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_path}")
    logger.info("Wrote results: %s", out_path)
    logger.info("Log written to: %s", Path(args.log))


def _mock_baseline(sample: Sample) -> str:
    """
    Intentionally weak baseline: guesses a frequent/naive answer.
    """
    if sample.benchmark in {"MVTecAD", "LEVIR-CD"}:
        return "no"
    if sample.benchmark == "MedMNIST":
        return "normal"
    if sample.benchmark == "ChartQA":
        return "0"
    return ""


def _mock_with_tools(sample: Sample) -> str:
    """
    Tool-aug heuristic: uses our tool outputs to answer the demo samples correctly.
    For real benchmarks, this becomes 'LLM + tool outputs'; this mock just proves the pipeline.
    """
    rgb0 = pil_to_rgb_array(sample.images[0])

    if sample.benchmark == "DocVQA":
        # detect if the central region is bright
        h, w = rgb0.shape[:2]
        center = rgb0[h // 2 - 20 : h // 2 + 20, w // 2 - 20 : w // 2 + 20]
        return "white" if center.mean() > 180 else "black"

    if sample.benchmark == "ChartQA":
        # count red pixels (demo image has a small red square)
        r = rgb0[..., 0].astype(np.int16)
        g = rgb0[..., 1].astype(np.int16)
        b = rgb0[..., 2].astype(np.int16)
        red = (r > 200) & (g < 80) & (b < 80)
        return str(int(red.sum()))

    if sample.benchmark in {"MVTecAD", "MedMNIST"}:
        feats = gabor_texture_features(rgb0)
        # arbitrary threshold that separates our synthetic "modified" image from the original
        if sample.benchmark == "MedMNIST":
            return "abnormal" if feats["energy_mean"] > 0.005 else "normal"
        return "yes" if feats["energy_mean"] > 0.005 else "no"

    if sample.benchmark == "LEVIR-CD" and len(sample.images) == 2:
        rgb1 = pil_to_rgb_array(sample.images[1])
        diff = ssim_diff(rgb0, rgb1)
        return "yes" if diff["ssim"] < 0.98 else "no"

    return ""


if __name__ == "__main__":
    main()

