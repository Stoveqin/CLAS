"""Structured prompt assembly.

The paper describes a five-part editing prompt. Keeping the parts explicit in
code makes the negative-constraint ablation a one-line switch and makes it
obvious what a generated prompt is made of::

    1. Edit Instruction      -- remove / add / replace / move / modify
    2. Target Localization   -- which object, which region
    3. Core Change           -- the intended modification
    4. Negative Constraints  -- what must NOT change
    5. Global Preservation   -- the rest of the scene must stay consistent

The compact, single-sentence prompts stored in the prompt libraries already pack
parts 1-3 and a negative constraint into one sentence, which is what the paper
reports. :class:`StructuredPrompt` is provided for users who want to build
prompts programmatically, or who want to ablate part 4 explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

PART_TITLES = (
    ("instruction", "Edit instruction"),
    ("target", "Target localization"),
    ("change", "Core change"),
    ("negative", "Negative constraints"),
    ("global", "Global preservation"),
)

#: Default text of part 5. Deliberately generic so it composes with any scene.
DEFAULT_GLOBAL_PRESERVATION = (
    "Keep the rest of the scene unchanged: the background, the lighting, the "
    "camera viewpoint and every object that is not named above must stay "
    "exactly as in the input image."
)


@dataclass
class StructuredPrompt:
    """A five-part editing prompt that renders to a labelled text block."""

    instruction: str
    change: str
    target: str = ""
    negative: List[str] = field(default_factory=list)
    global_preservation: str = DEFAULT_GLOBAL_PRESERVATION
    #: Render section headers; disable for a compact single-paragraph prompt.
    with_headers: bool = True
    #: Language of the section headers (the body text is passed through as is).
    language: str = "en"

    _HEADERS = {
        "en": dict(PART_TITLES),
        "zh": (
            ("instruction", "编辑指令"),
            ("target", "目标定位"),
            ("change", "核心改动"),
            ("negative", "负向约束"),
            ("global", "全局保持"),
        ),
    }

    def parts(self) -> List[tuple[str, str]]:
        """Return the non-empty parts as ``(key, text)`` pairs."""
        values = {
            "instruction": self.instruction.strip(),
            "target": self.target.strip(),
            "change": self.change.strip(),
            "negative": "; ".join(x.strip() for x in self.negative if x.strip()),
            "global": self.global_preservation.strip(),
        }
        return [(key, values[key]) for key, _ in PART_TITLES if values[key]]

    def render(self) -> str:
        parts = self.parts()
        if not self.with_headers:
            return ". ".join(text.rstrip(". ") for _, text in parts) + "."

        titles = dict(self._HEADERS.get(self.language, self._HEADERS["en"]))
        lines = []
        for key, text in parts:
            lines.append(f"{titles[key]}: {text}")
        return "\n".join(lines)

    def without_negative(self) -> "StructuredPrompt":
        """Return a copy with part 4 removed (the paper's ``w/o neg.`` arm)."""
        return StructuredPrompt(
            instruction=self.instruction,
            change=self.change,
            target=self.target,
            negative=[],
            global_preservation=self.global_preservation,
            with_headers=self.with_headers,
            language=self.language,
        )

    @classmethod
    def from_parts(cls, instruction: str, core_change: str,
                   target: str = "", negative: Optional[Iterable[str]] = None,
                   global_preservation: str = DEFAULT_GLOBAL_PRESERVATION,
                   **kwargs: object) -> "StructuredPrompt":
        return cls(
            instruction=instruction,
            change=core_change,
            target=target,
            negative=list(negative or []),
            global_preservation=global_preservation,
            **kwargs,  # type: ignore[arg-type]
        )


def compose(
    instruction: str,
    core_change: str,
    target: str = "",
    negative: Optional[Sequence[str]] = None,
    global_preservation: str = DEFAULT_GLOBAL_PRESERVATION,
    with_headers: bool = True,
    language: str = "en",
) -> str:
    """Convenience wrapper: build and render a :class:`StructuredPrompt`."""
    return StructuredPrompt(
        instruction=instruction,
        change=core_change,
        target=target,
        negative=list(negative or []),
        global_preservation=global_preservation,
        with_headers=with_headers,
        language=language,
    ).render()


__all__ = [
    "PART_TITLES",
    "DEFAULT_GLOBAL_PRESERVATION",
    "StructuredPrompt",
    "compose",
]
