"""Stripping negative constraints for the ablation arm.

The paper's headline ablation removes part 4 of the editing prompt (the negative
constraints) while keeping everything else — the model, the judge, the retry
budget and the matched cases — identical. Doing that on free-form prompt text
needs a rule-based splitter, and the splitter has to be *auditable*: every
removed clause is recorded so the ablation can be reviewed before it is run.

The algorithm works in two passes:

1. **Sentence level.** The prompt is split on strong separators (``;``, ``.``,
   ``!``, ``?``, ``；``, ``。``, ``！``, ``？``). A sentence containing no negative
   marker is kept whole.
2. **Clause salvage.** A negative sentence is split on commas and the longest
   leading run of non-negative fragments is retained. This is what rescues
   ``"Add only oranges, with the other amounts unchanged"`` into ``"Add only
   oranges"`` instead of dropping the whole sentence.

Two families of marker are recognised:

* explicit prohibitions — ``do not``, ``never``, ``must not``, ``avoid``, ``别``,
  ``不要``, ``绝对不要``, ``严禁``, ``禁止``;
* preservation clauses — ``keep ... unchanged``, ``stay exactly as is``,
  ``remain the same``, ``保持不变``, ``原样保留``.

Clauses that merely *emphasise* the edit (``make sure the change is clearly
visible``, ``务必产生可见变化``) are positive and must be kept: deleting them would
change two factors at once and invalidate the comparison.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

#: Sentence separators. Commas are deliberately *not* here; they are handled by
#: the salvage pass so that "do X, keep Y unchanged" does not lose "do X".
SENTENCE_SPLIT = re.compile(r"[;；。.!?！？]+|\n+")

#: Clause separators used inside a negative sentence by the salvage pass.
CLAUSE_SPLIT = re.compile(r"[,，]+")

#: A clause is negative if it matches any of these patterns.
NEGATIVE_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in (
        r"\bdo not\b", r"\bdon'?t\b",
        r"\bnever\b", r"\bmust not\b", r"\bmustn'?t\b", r"\bshould not\b",
        r"\bavoid\b", r"\bwithout (?:adding|changing|altering|deleting|removing|touching)\b",
        r"\bno (?:new|additional|extra) ",
        r"\bkeep(?:s|ing)?\b[^.;]*\b(?:unchanged|intact|as is|exactly|untouched|natural)\b",
        r"\bstay(?:s|ing)? (?:exactly )?(?:as (?:it|they) (?:is|are)|as is|unchanged|intact)\b",
        r"\bmust stay\b[^.;]*\b(?:natural|realistic|unchanged|intact|correct)\b",
        r"\bneeds? to be (?:removed|deleted)\b",
        r"\bremain(?:s|ing)? (?:unchanged|intact|the same)\b",
        r"\bunchanged\b", r"\bunaffected\b", r"\buntouched\b",
        r"\bpreserv(?:e|ed|ing)\b.*\b(?:unchanged|intact)\b",
    )
) + tuple(
    re.compile(pattern) for pattern in (
        r"不要", r"不得", r"不能", r"不可", r"严禁", r"禁止", r"绝对不",
        r"切勿", r"勿", r"避免", r"别",
        r"保持不变", r"保持原样", r"原样保留", r"保持不动", r"不受影响",
        r"维持原样", r"不改变", r"不修改", r"不要修改", r"不要改变",
        r"不变", r"原样", r"保持",
    )
)

#: Clauses containing these are emphatic positives even if they look negative.
POSITIVE_GUARDS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in (
        r"make sure\b.*\bvisible", r"clearly visible", r"visible change",
        r"\bso that\b.*\b(?:visible|clearly)\b",
        # Descriptions of the target violation, not constraints on the edit.
        r"\bdoes not (?:match|belong|correspond|align|fit)\b",
        r"\bthat does not\b", r"\bwhich does not\b",
        r"不匹配", r"不该出现", r"不属于",
        r"务必", r"产生可见变化",
    )
)

#: A salvaged prefix must carry at least this many word-ish tokens.
MIN_WORDS = 2
MIN_CJK = 3


@dataclass
class StripResult:
    """Outcome of stripping one prompt."""

    original: str
    stripped: str
    kept: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)

    @property
    def n_removed(self) -> int:
        return len(self.removed)

    @property
    def emptied(self) -> bool:
        return not self.stripped.strip()

    def to_dict(self) -> dict:
        return {
            "original": self.original,
            "stripped": self.stripped,
            "kept": self.kept,
            "removed": self.removed,
        }


def _looks_english(text: str) -> bool:
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    cjk = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    return latin > cjk


def _token_count(text: str) -> int:
    words = len(re.findall(r"[A-Za-z0-9]+", text))
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    return max(words, cjk)


def split_sentences(prompt: str) -> List[str]:
    """Split a prompt into sentences on strong separators only."""
    return [part.strip() for part in SENTENCE_SPLIT.split(prompt or "") if part.strip()]


def split_clauses(sentence: str) -> List[str]:
    """Split a sentence into comma-separated fragments."""
    return [part.strip() for part in CLAUSE_SPLIT.split(sentence) if part.strip()]


def is_negative(clause: str) -> bool:
    """Decide whether one clause is a negative constraint."""
    text = (clause or "").strip()
    if not text:
        return False

    # A guard at the very start marks an emphatic positive ("make sure the
    # change is clearly visible"), but only when nothing negative follows it.
    for guard in POSITIVE_GUARDS:
        match = guard.search(text)
        if match and match.start() <= 2:
            remainder = text[match.end():]
            if not any(pattern.search(remainder) for pattern in NEGATIVE_PATTERNS):
                return False
            break

    return any(pattern.search(text) for pattern in NEGATIVE_PATTERNS)


def _salvage_prefix(sentence: str) -> Tuple[str, List[str]]:
    """Longest leading run of non-negative comma fragments in a negative sentence."""
    kept: List[str] = []
    for fragment in split_clauses(sentence):
        if is_negative(fragment):
            break
        kept.append(fragment)
    prefix = ", ".join(kept).strip(" ,，")
    if prefix and _token_count(prefix) < (MIN_WORDS if _looks_english(prefix) else MIN_CJK):
        prefix = ""
    removed = split_clauses(sentence)[len(kept):] if kept else split_clauses(sentence)
    return prefix, removed


def strip_negative(prompt: str, *, keep_first: bool = True) -> StripResult:
    """Remove negative-constraint clauses from ``prompt``.

    If everything is negative, the first sentence is retained so the ablation arm
    still receives a usable instruction.
    """
    sentences = split_sentences(prompt)
    kept: List[str] = []
    removed: List[str] = []

    for sentence in sentences:
        if not is_negative(sentence):
            kept.append(sentence)
            continue
        prefix, dropped = _salvage_prefix(sentence)
        if prefix:
            kept.append(prefix)
        removed.extend(dropped or [sentence])

    if not kept and sentences and keep_first:
        kept = [sentences[0]]
        removed = sentences[1:]

    joiner = "; " if _looks_english(prompt) else "，"
    stripped = joiner.join(part.strip(" ,，;；") for part in kept if part.strip())
    return StripResult(
        original=prompt,
        stripped=stripped.strip(),
        kept=kept,
        removed=[item.strip(" ,，;；") for item in removed if item.strip()],
    )


def strip_library(library, output=None):
    """Strip every prompt of a :class:`PromptLibrary`, returning a review table.

    Parameters
    ----------
    library:
        A ``PromptLibrary``. The returned library is a copy with the negative
        clauses removed from every prompt.
    output:
        Optional path; when given the stripped library is written as JSON.
    """
    from .library import AnomalySpec, PromptLibrary, SceneSpec

    scenes = {}
    rows = []
    for scene in library:
        anomalies = {}
        for spec in scene.anomalies.values():
            stripped_prompts = []
            for prompt in spec.prompts:
                result = strip_negative(prompt)
                stripped_prompts.append(result.stripped)
                rows.append({
                    "scene": scene.name,
                    "anomaly_type": spec.type,
                    "original": prompt,
                    "stripped": result.stripped,
                    "removed": result.removed,
                    "n_removed": result.n_removed,
                })
            anomalies[spec.type] = AnomalySpec(
                type=spec.type,
                anomaly_desc=spec.anomaly_desc,
                prompts=stripped_prompts,
                constraint=spec.constraint,
                type_zh=spec.type_zh,
            )
        scenes[scene.name] = SceneSpec(
            name=scene.name, dataset=scene.dataset,
            normal_desc=scene.normal_desc, anomalies=anomalies,
        )

    stripped_library = PromptLibrary(scenes, dataset=library.dataset,
                                     language=library.language)
    if output is not None:
        stripped_library.to_file(output)
    return stripped_library, rows


def review_markdown(rows: Sequence[dict],
                    title: str = "Negative-constraint removal") -> str:
    """Render a markdown table so the ablation prompts can be reviewed."""
    lines = [f"# {title}", "", f"{len(rows)} prompts reviewed.", "",
             "| scene | type | original | stripped | removed clauses |",
             "|---|---|---|---|---|"]

    def esc(text: str) -> str:
        return (text or "").replace("|", "\\|").replace("\n", " ")

    for row in rows:
        lines.append(
            f"| {esc(row['scene'])} | {esc(row['anomaly_type'])} | "
            f"{esc(row['original'])} | {esc(row['stripped']) or '**(empty)**'} | "
            f"{esc(' / '.join(row['removed']))} |"
        )
    return "\n".join(lines) + "\n"


__all__ = [
    "NEGATIVE_PATTERNS",
    "POSITIVE_GUARDS",
    "SENTENCE_SPLIT",
    "StripResult",
    "split_sentences",
    "split_clauses",
    "is_negative",
    "strip_negative",
    "strip_library",
    "review_markdown",
]
