from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any, Iterable

from dotenv import load_dotenv
from openai import OpenAI
import os


def _png_b64_from_bytes(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


@dataclass(frozen=True)
class ImageInput:
    png_bytes: bytes

    def to_openai_content(self) -> dict[str, Any]:
        b64 = _png_b64_from_bytes(self.png_bytes)
        return {
            "type": "input_image",
            "image_url": f"data:image/png;base64,{b64}",
        }


class VisionLLM:
    def __init__(self, model: str):
        load_dotenv()
        self.enabled = bool(os.getenv("OPENAI_API_KEY"))
        self.client = OpenAI() if self.enabled else None
        self.model = model

    def ask(self, text: str, images: Iterable[ImageInput] = ()) -> str:
        if not self.enabled or self.client is None:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Set it in `.env` (see `.env.example`) "
                "or run eval_runner.py with --mock to generate demo plots without calling an LLM."
            )
        content: list[dict[str, Any]] = [{"type": "input_text", "text": text}]
        for img in images:
            content.append(img.to_openai_content())

        resp = self.client.responses.create(
            model=self.model,
            input=[{"role": "user", "content": content}],
        )
        return (resp.output_text or "").strip()

