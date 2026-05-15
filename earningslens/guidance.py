from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from earningslens import prompts
from earningslens.local_llm import generate_text
from earningslens.models import Transcript

LOGGER = logging.getLogger(__name__)
WORD_RE = re.compile(r"\S+")

VALID_DIRECTIONS = {"raise", "cut", "maintain", "withdraw", "new", "reaffirm"}


@dataclass
class GuidanceItem:
    metric: str
    direction: str
    value: str
    time_period: str
    statement: str


def _truncate(text: str, max_words: int = 900) -> str:
    words = WORD_RE.findall(text)
    if len(words) <= max_words:
        return text
    head = max_words * 2 // 3
    tail = max_words - head
    return " ".join(words[:head] + ["..."] + words[-tail:])


def _extract_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON found in response.")
    return json.loads(text[start:end + 1])


def detect_guidance(transcript: Transcript, company: str, quarter: str) -> list[GuidanceItem]:
    prepared_text = transcript.prepared_text
    if not prepared_text.strip():
        return []

    prompt = prompts.GUIDANCE_EXTRACTION_PROMPT.format(
        company=company,
        quarter=quarter,
        prepared_text=_truncate(prepared_text),
    )
    retry_suffix = (
        "\n\nIMPORTANT: Respond with a single valid JSON object only. "
        "No markdown, no code fences, no commentary."
    )

    for attempt in range(2):
        response = generate_text(
            prompt if attempt == 0 else prompt + retry_suffix,
            max_new_tokens=512,
        )
        try:
            payload = _extract_json(response)
            items = payload.get("guidance", [])
            result: list[GuidanceItem] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                direction = str(item.get("direction", "")).strip().lower()
                if direction not in VALID_DIRECTIONS:
                    direction = "new"
                result.append(GuidanceItem(
                    metric=str(item.get("metric", "")).strip(),
                    direction=direction,
                    value=str(item.get("value", "")).strip(),
                    time_period=str(item.get("time_period", "")).strip(),
                    statement=str(item.get("statement", "")).strip(),
                ))
            return result
        except (json.JSONDecodeError, ValueError) as exc:
            LOGGER.warning(
                "Guidance parse failed on attempt %s: %s. Raw: %r",
                attempt + 1, exc, response[:400],
            )

    LOGGER.warning("Guidance extraction failed after retries.")
    return []
