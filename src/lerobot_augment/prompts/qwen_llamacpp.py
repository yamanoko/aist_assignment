"""Qwen2.5-Instruct prompt generator backed by llama-cpp-python.

We deliberately keep ``llama_cpp`` as a lazy import so the bulk of the
codebase (and the unit tests) can run on machines without it installed. The
generator is also a context manager so the underlying ``Llama`` object — which
holds GGUF weights in RAM/VRAM — is released as soon as Stage 1 finishes.

The LLM is asked to produce a strict JSON array. We retry up to
``max_retries`` times if parsing fails, then fall back to the static template
list in :mod:`prompts.base` so Stage 1 always succeeds.
"""

from __future__ import annotations

import gc
import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .base import Prompt, fallback_prompts

if TYPE_CHECKING:
    from llama_cpp import Llama  # only for type checking; never executed at runtime here


logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = (
    "You are a prompt engineer for a text-to-image diffusion model. Your job is "
    "to propose visual variations of a single physical object so that a robot "
    "learning dataset can be visually diversified without changing the object's "
    "shape, size, or position. You must respond with a strict JSON array — no "
    "explanations, no markdown fences, no surrounding text."
)


def _user_prompt(target_object: str, num: int) -> str:
    return (
        f"Target object: '{target_object}'.\n"
        f"Generate {num} visually distinct variants of this object. Each variant "
        f"must keep the same overall shape, size, and position so that an "
        f"inpainting model can swap the texture without breaking the scene.\n\n"
        f"Output JSON schema (an array of {num} objects):\n"
        "[\n"
        "  {\n"
        '    "label": "snake_case_short_name",\n'
        '    "positive": "detailed positive prompt suitable for stable diffusion inpainting, '
        'mentioning material, color, texture, and asking for the same shape/size/position/lighting",\n'
        '    "negative": "comma-separated short negative prompt"\n'
        "  }\n"
        "]\n\n"
        "Return ONLY the JSON array, nothing else."
    )


def _strip_code_fences(text: str) -> str:
    """LLMs sometimes wrap JSON in ```json ... ``` fences; strip them defensively."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    return text.strip()


def _extract_first_json_array(text: str) -> str | None:
    """Find and return the first balanced ``[...]`` substring, or None."""
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0 and start >= 0:
                return text[start : i + 1]
    return None


def _parse_response(raw: str, target_object: str, num: int) -> list[Prompt] | None:
    """Try to coerce *raw* LLM output into a list of *num* prompts. Return None on failure."""
    cleaned = _strip_code_fences(raw)
    extracted = _extract_first_json_array(cleaned) or cleaned
    try:
        parsed: Any = json.loads(extracted)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list) or not parsed:
        return None

    out: list[Prompt] = []
    for i, item in enumerate(parsed[:num]):
        if not isinstance(item, dict):
            return None
        try:
            label = str(item["label"]).strip().replace(" ", "_")
            positive = str(item["positive"]).strip()
            negative = str(item.get("negative", "")).strip()
        except KeyError:
            return None
        if not label or not positive:
            return None
        out.append(
            Prompt(
                prompt_id=i,
                label=label,
                positive=positive,
                negative=negative,
                source_object=target_object,
            )
        )
    if len(out) < num:
        return None
    return out


class QwenLlamaCppPromptGenerator:
    """Concrete :class:`PromptGenerator` using llama-cpp-python + a GGUF model."""

    def __init__(
        self,
        gguf_path: Path,
        *,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        max_retries: int = 3,
        temperature: float = 0.8,
    ) -> None:
        self.gguf_path = Path(gguf_path)
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.max_retries = max_retries
        self.temperature = temperature
        self._llm: Llama | None = None

    # --- Context manager ---

    def __enter__(self) -> QwenLlamaCppPromptGenerator:
        if not self.gguf_path.is_file():
            raise FileNotFoundError(
                f"Qwen GGUF model not found at: {self.gguf_path}. "
                "Run scripts/download_models.py to fetch it."
            )
        # Imported here so the module remains importable on machines without llama-cpp.
        from llama_cpp import Llama

        logger.info(
            "loading_llm",
            extra={
                "path": str(self.gguf_path),
                "n_ctx": self.n_ctx,
                "n_gpu_layers": self.n_gpu_layers,
            },
        )
        self._llm = Llama(
            model_path=str(self.gguf_path),
            n_ctx=self.n_ctx,
            n_gpu_layers=self.n_gpu_layers,
            verbose=False,
        )
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        # Release GGUF weights and any associated CUDA buffers.
        self._llm = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # --- Generation ---

    def generate(self, target_object: str, num: int, seed: int) -> list[Prompt]:
        if self._llm is None:
            raise RuntimeError("QwenLlamaCppPromptGenerator must be used as a context manager")
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _user_prompt(target_object, num)},
        ]

        for attempt in range(1, self.max_retries + 1):
            try:
                # llama-cpp-python's chat completion respects per-call seeds when
                # passed via the constructor; we vary the user-side temperature
                # mildly between attempts to avoid producing the exact same
                # malformed output twice.
                resp = self._llm.create_chat_completion(
                    messages=messages,
                    temperature=self.temperature + 0.1 * (attempt - 1),
                    max_tokens=2048,
                    seed=seed + attempt,
                )
                raw = resp["choices"][0]["message"]["content"]
            except Exception:
                logger.exception("llm_call_failed", extra={"attempt": attempt})
                continue

            prompts = _parse_response(raw, target_object, num)
            if prompts is not None:
                return prompts
            logger.warning(
                "llm_output_unparseable",
                extra={"attempt": attempt, "raw_preview": raw[:200]},
            )

        logger.warning("llm_falling_back_to_templates", extra={"target": target_object, "num": num})
        return fallback_prompts(target_object, num)
