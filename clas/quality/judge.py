"""VLM-based quality screening: the five-criterion check and bounded retry.

The judge is shown the source normal image, the generated image and an
*objective* description of the intended anomalous state, and returns five
binary verdicts::

    v1  target anomaly present       -- does the requested anomaly appear?
    v2  change visible               -- is the modification clearly perceptible?
    v3  non-target parts preserved   -- are unedited regions consistent?
    v4  target objects modified      -- were the right objects touched?
    v5  no unrelated change          -- is there no unintended modification?

A sample passes only when all five hold (Eq. 2 in the paper). The judge is
deliberately *objective*: it is never shown the editing instruction, because
that would ask it to grade the model against its own request rather than
against the scene.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from PIL import Image

from ..config import JudgeConfig
from ..utils.http import APIError, ChatClient
from ..utils.image import encode_image
from ..utils.log import detail, warn
from ..utils.parsing import extract_text, parse_json_block

#: The five criteria, in canonical order, with the polarity that counts as pass.
CRITERIA: tuple[tuple[str, bool], ...] = (
    ("target_anomaly_present", True),
    ("change_visible", True),
    ("non_target_parts_preserved", True),
    ("wrong_object_changed", False),   # negative criterion: False means pass
    ("extra_unrelated_change", False),  # negative criterion: False means pass
)

CRITERIA_LABELS = {
    "target_anomaly_present": "target anomaly present",
    "change_visible": "change visible",
    "non_target_parts_preserved": "non-target preserved",
    "wrong_object_changed": "wrong object changed",
    "extra_unrelated_change": "extra unrelated change",
}

ANOMALY_JUDGE_PROMPT = """\
You are a quality inspector for synthesised logical anomalies.

Image 1 is the ORIGINAL NORMAL image.
Image 2 is the GENERATED image, which should contain ONE intended logical anomaly.

Scene: {scene}
Normal state (what image 1 satisfies): {normal_desc}
Intended anomalous state (what image 2 should show): {anomaly_desc}

This is a LOGICAL anomaly: most of the scene must stay normal and only the
listed logical relation is violated. Do not fail an image merely because it
still contains normal objects.

Judge image 2 against these five criteria:
1. target_anomaly_present: the intended anomalous state described above is
   actually visible.
2. change_visible: the modification is clearly perceptible, not a no-op.
3. non_target_parts_preserved: regions that should not be edited still match
   image 1 in layout, lighting and appearance.
4. wrong_object_changed: a DIFFERENT object than the one named above was
   modified (true means the edit targeted the wrong object).
5. extra_unrelated_change: there are unintended modifications elsewhere.

Reply with ONLY this JSON object, no surrounding prose:
{{
  "target_anomaly_present": true or false,
  "change_visible": true or false,
  "non_target_parts_preserved": true or false,
  "wrong_object_changed": true or false,
  "extra_unrelated_change": true or false,
  "confidence": a number between 0 and 1,
  "reason": "one short sentence"
}}"""

NORMAL_JUDGE_PROMPT = """\
You are a quality inspector for synthesised NORMAL samples.

Image 1 is the ORIGINAL NORMAL image.
Image 2 is the GENERATED image, which must ALSO be a valid normal sample of the
same product/scene, possibly with slight benign re-arrangement.

Scene: {scene}
Normal state that must hold: {normal_desc}

A small amount of benign variation is allowed (object order inside the same
region, angle, slight offset, texture, lighting). Any LOGICAL violation is not:
wrong count, wrong category, wrong region, wrong colour/length/order, a broken
structure, or an object that should not exist.

Reply with ONLY this JSON object, no surrounding prose:
{{
  "normal_logic_correct": true or false,
  "anomaly_present": true or false,
  "quantity_correct": true or false,
  "type_correct": true or false,
  "placement_relation_correct": true or false,
  "extra_unrelated_change": true or false,
  "confidence": a number between 0 and 1,
  "reason": "one short sentence"
}}"""


@dataclass
class JudgeVerdict:
    """The judge's answer plus bookkeeping for the cost table."""

    passed: bool
    criteria: Dict[str, bool] = field(default_factory=dict)
    confidence: Optional[float] = None
    reason: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)
    model: str = ""
    latency_s: float = 0.0

    def failed_criteria(self) -> List[str]:
        return [name for name, positive in CRITERIA
                if self.criteria.get(name) is not positive]

    def summary(self) -> str:
        marks = []
        for name, positive in CRITERIA:
            value = self.criteria.get(name)
            ok = value is positive
            marks.append(f"{CRITERIA_LABELS[name]}{'Y' if ok else 'N'}")
        return " | ".join(marks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pass": self.passed,
            **{name: self.criteria.get(name) for name, _ in CRITERIA},
            "confidence": self.confidence,
            "reason": self.reason,
            "judge_model": self.model,
            "judge_latency_s": round(self.latency_s, 2),
        }


class QualityJudge:
    """Wraps the VLM judge endpoint."""

    def __init__(self, config: Optional[JudgeConfig] = None,
                 client: Optional[ChatClient] = None) -> None:
        self.config = config or JudgeConfig()
        self._client = client

    @property
    def client(self) -> ChatClient:
        if self._client is None:
            self._client = ChatClient(
                url=self.config.chat_completions_url(),
                api_key=self.config.api_key,
                timeout=self.config.timeout,
                max_retries=self.config.max_http_retries,
            )
        return self._client

    # -- anomalous sample --------------------------------------------------
    def check_anomaly(
        self,
        source: Image.Image,
        generated: Image.Image,
        *,
        scene: str,
        normal_desc: str,
        anomaly_desc: str,
    ) -> JudgeVerdict:
        prompt = ANOMALY_JUDGE_PROMPT.format(
            scene=scene, normal_desc=normal_desc, anomaly_desc=anomaly_desc
        )
        verdict = self._ask(prompt, source, generated, criteria=CRITERIA,
                            labels=("Image 1 (normal): ", "Image 2 (generated): "))
        return verdict

    # -- normal sample -----------------------------------------------------
    def check_normal(
        self,
        source: Image.Image,
        generated: Image.Image,
        *,
        scene: str,
        normal_desc: str,
    ) -> JudgeVerdict:
        prompt = NORMAL_JUDGE_PROMPT.format(scene=scene, normal_desc=normal_desc)
        criteria = (
            ("normal_logic_correct", True),
            ("anomaly_present", False),
            ("quantity_correct", True),
            ("type_correct", True),
            ("placement_relation_correct", True),
            ("extra_unrelated_change", False),
        )
        return self._ask(prompt, source, generated, criteria=criteria,
                         labels=("Image 1 (normal): ", "Image 2 (generated): "))

    # -- transport ---------------------------------------------------------
    def _ask(
        self,
        prompt: str,
        source: Image.Image,
        generated: Image.Image,
        *,
        criteria: tuple[tuple[str, bool], ...],
        labels: tuple[str, str],
    ) -> JudgeVerdict:
        src_payload, src_mime = encode_image(source)
        gen_payload, gen_mime = encode_image(generated)
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "text", "text": labels[0]},
                {"type": "image_url",
                 "image_url": {"url": f"data:{src_mime};base64,{src_payload}"}},
                {"type": "text", "text": labels[1]},
                {"type": "image_url",
                 "image_url": {"url": f"data:{gen_mime};base64,{gen_payload}"}},
            ],
        }]

        result = self.client.chat(
            self.config.model, messages, temperature=self.config.temperature
        )
        text = extract_text(result.content)
        try:
            payload = parse_json_block(text)
        except ValueError as exc:
            warn(f"Judge returned unparsable output, treating as failure: {exc}")
            payload = {}

        verdict = self._build(payload, criteria)
        verdict.model = self.config.model
        verdict.latency_s = result.latency_s
        detail(f"judge: {verdict.summary()} reason={verdict.reason!r}")
        return verdict

    @staticmethod
    def _build(payload: Dict[str, Any],
               criteria: tuple[tuple[str, bool], ...]) -> JudgeVerdict:
        values: Dict[str, bool] = {}
        for name, _ in criteria:
            values[name] = bool(payload.get(name, False))

        passed = True
        for name, positive in criteria:
            if values[name] is not positive:
                passed = False
                break

        confidence = payload.get("confidence")
        try:
            confidence = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            confidence = None

        return JudgeVerdict(
            passed=passed,
            criteria=values,
            confidence=confidence,
            reason=str(payload.get("reason", "")),
            raw=payload,
        )


def format_verdict(verdict: JudgeVerdict) -> str:
    """One-line human readable verdict."""
    flag = "PASS" if verdict.passed else "FAIL"
    return f"[{flag}] {verdict.summary()} :: {verdict.reason}"


__all__ = [
    "CRITERIA",
    "CRITERIA_LABELS",
    "ANOMALY_JUDGE_PROMPT",
    "NORMAL_JUDGE_PROMPT",
    "JudgeVerdict",
    "QualityJudge",
    "format_verdict",
    "APIError",
]
