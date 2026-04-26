"""Public types and Protocol for prompt generation.

Stage 1 produces a list of :class:`Prompt` objects that drive the inpainting
stage. We hide the concrete LLM behind a :class:`PromptGenerator` Protocol so
that tests can inject a deterministic fake without pulling in llama-cpp /
torch / model weights.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class Prompt:
    prompt_id: int
    label: str  # short slug, used to build augmented task strings and dir names
    positive: str  # text fed to the diffusion model as the positive prompt
    negative: str  # negative prompt (what to avoid)
    source_object: str  # the original object the prompt is replacing visually

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Prompt:
        return cls(
            prompt_id=int(data["prompt_id"]),
            label=str(data["label"]),
            positive=str(data["positive"]),
            negative=str(data["negative"]),
            source_object=str(data["source_object"]),
        )


class PromptGenerator(Protocol):
    """Anything that can produce a list of Prompts for a target object.

    Implementations are expected to be context-managed so they can release
    GPU/CPU resources on ``__exit__`` (Qwen via llama-cpp does this).
    """

    def generate(self, target_object: str, num: int, seed: int) -> list[Prompt]: ...

    def __enter__(self) -> PromptGenerator: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...


# ----- Fallback templates ----------------------------------------------- #
# Used when the LLM either fails to load or produces unparseable output.
# Tuned for the "white paper cup" target but written generically; the LLM is
# expected to do better but these guarantee Stage 1 always returns something.

_FALLBACK_VARIANTS: Sequence[tuple[str, str, str]] = (
    (
        "kraft_brown_paper_cup",
        "a kraft brown paper cup with subtle ribbed texture",
        "deformed, blurry, melted, different shape, white",
    ),
    (
        "red_plastic_cup",
        "a glossy red plastic cup with smooth surface",
        "deformed, blurry, paper texture, different shape",
    ),
    (
        "blue_ceramic_mug",
        "a matte blue ceramic mug with subtle reflections",
        "deformed, blurry, transparent, different shape",
    ),
    (
        "wooden_cup",
        "a hand-carved wooden cup with visible grain",
        "deformed, blurry, plastic, different shape",
    ),
    (
        "stainless_steel_cup",
        "a brushed stainless steel cup with metallic reflections",
        "deformed, blurry, paper, different shape",
    ),
    (
        "speckled_ceramic_cup",
        "a white ceramic cup with black speckles",
        "deformed, blurry, plastic, different shape",
    ),
    (
        "paisley_paper_cup",
        "a paper cup printed with a colorful paisley pattern",
        "deformed, blurry, plain white, different shape",
    ),
    (
        "transparent_glass_cup",
        "a clear glass cup with subtle highlights and slight reflections",
        "deformed, blurry, opaque white, different shape",
    ),
)


def fallback_prompts(target_object: str, num: int) -> list[Prompt]:
    """Return *num* deterministic fallback prompts for *target_object*."""
    if num <= 0:
        return []
    out: list[Prompt] = []
    for i in range(num):
        slug, positive, negative = _FALLBACK_VARIANTS[i % len(_FALLBACK_VARIANTS)]
        # Splice the target object name into the positive prompt for clarity.
        positive_full = (
            f"{positive}, replacing a {target_object}, "
            "same shape, same size, same position, same lighting, photorealistic"
        )
        out.append(
            Prompt(
                prompt_id=i,
                label=slug,
                positive=positive_full,
                negative=negative,
                source_object=target_object,
            )
        )
    return out
