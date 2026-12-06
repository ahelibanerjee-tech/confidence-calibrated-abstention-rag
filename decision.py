"""
Abstention decision layer.

Decides, from the confidence score, whether the system should answer,
answer with a caution, or abstain (refuse to answer).
"""

from dataclasses import dataclass

from config import HIGH_CONFIDENCE_THRESHOLD, ABSTAIN_THRESHOLD
from confidence import classify_confidence

ANSWER = "answer"
ANSWER_WITH_CAUTION = "answer_with_caution"
ABSTAIN = "abstain"


@dataclass
class Decision:
    action: str
    confidence: float
    level: str
    reason: str

    @property
    def should_answer(self):
        return self.action != ABSTAIN


def make_decision(
    confidence,
    high_threshold=HIGH_CONFIDENCE_THRESHOLD,
    abstain_threshold=ABSTAIN_THRESHOLD
):
    """Return a Decision for the given confidence score (0-100)."""

    if abstain_threshold > high_threshold:
        raise ValueError("abstain_threshold cannot be above high_threshold")

    level = classify_confidence(confidence, high_threshold, abstain_threshold)

    if level == "High":
        return Decision(
            ANSWER, confidence, level,
            f"Confidence {confidence:.2f}% is at or above {high_threshold:.0f}%."
        )

    if level == "Medium":
        return Decision(
            ANSWER_WITH_CAUTION, confidence, level,
            f"Confidence {confidence:.2f}% is between {abstain_threshold:.0f}% "
            f"and {high_threshold:.0f}%, so the answer may be incomplete."
        )

    return Decision(
        ABSTAIN, confidence, level,
        f"Confidence {confidence:.2f}% is below the abstention threshold "
        f"of {abstain_threshold:.0f}%; the retrieved evidence is not "
        "reliable enough to answer."
    )
