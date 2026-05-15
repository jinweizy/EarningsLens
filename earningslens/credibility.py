from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from earningslens.models import EvasionScore


@dataclass
class SpeakerCredibility:
    speaker: str
    n_pairs: int
    avg_responsiveness: float
    flagged_count: int
    credibility_score: float


def score_credibility(evasions: list[EvasionScore]) -> list[SpeakerCredibility]:
    speaker_buckets: dict[str, list[EvasionScore]] = defaultdict(list)
    for item in evasions:
        if item.answer_speaker and not item.low_confidence:
            speaker_buckets[item.answer_speaker].append(item)

    results: list[SpeakerCredibility] = []
    for speaker, items in speaker_buckets.items():
        scores = [item.responsiveness for item in items if item.responsiveness is not None]
        if not scores:
            continue
        avg = sum(scores) / len(scores)
        flagged = sum(1 for item in items if item.flagged)
        results.append(SpeakerCredibility(
            speaker=speaker,
            n_pairs=len(items),
            avg_responsiveness=round(avg, 2),
            flagged_count=flagged,
            credibility_score=round(avg * 10, 1),
        ))

    results.sort(key=lambda x: x.credibility_score)
    return results
