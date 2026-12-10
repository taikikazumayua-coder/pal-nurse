"""Observation model and priority rules.

The rules here are deliberately simple, explicit, and rule-based.
pal must never turn an observation into a medical judgment: it only
classifies how urgently a human should look, and says why.
"""

from dataclasses import dataclass, field
from enum import IntEnum


class Priority(IntEnum):
    """How urgently the nurse should check on the patient."""

    NORMAL = 0  # Nothing unusual; log only.
    ATTENTION = 1  # Something differs from usual; tell the nurse at next round.
    URGENT = 2  # Tell the nurse now.


# Words in a patient's own reply that mean "I am not okay", in the patient's
# own words. This is the patient's self-report, not pal's interpretation.
DISTRESS_KEYWORDS: tuple[str, ...] = (
    "苦しい",
    "痛い",
    "つらい",
    "息が",
    "気持ち悪い",
    "助けて",
    "苦しいです",
)

# Facial-expression categories treated as different from a calm baseline.
# The vision layer reports categories only; pal does not infer a diagnosis.
DISTRESS_EXPRESSIONS: frozenset[str] = frozenset(
    {"PAIN", "DISTRESSED", "CRYING"}
)


@dataclass
class Observation:
    """One check-in's worth of what pal noticed.

    Attributes:
        expression: Facial-expression category from the vision layer
            (e.g. "CALM", "PAIN"), or None when the face was not visible.
        reply_text: What the patient said in reply to pal's check-in,
            transcribed. Empty string when there was no reply.
        responded: Whether the patient responded at all to the check-in.
        monitor_alarm: Whether a bedside monitor alarm is sounding.
    """

    expression: str | None = None
    reply_text: str = ""
    responded: bool = True
    monitor_alarm: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class Assessment:
    """The result of applying the priority rules to one observation."""

    priority: Priority
    reasons: list[str]


def assess(obs: Observation) -> Assessment:
    """Classify one observation into a priority, with reasons.

    Rules, in order of weight:
        1. Monitor alarm + patient not responding -> URGENT.
        2. Patient's own words report distress -> URGENT.
        3. Distressed expression + no verbal denial -> ATTENTION or URGENT.
        4. No response to a check-in (no alarm) -> ATTENTION.
        5. Otherwise -> NORMAL.

    Args:
        obs: The observation from one check-in cycle.

    Returns:
        An Assessment with the priority and human-readable reasons.
        The reasons are part of the product: the nurse sees *why*.
    """
    reasons: list[str] = []

    distress_words = [w for w in DISTRESS_KEYWORDS if w in obs.reply_text]
    distressed_face = obs.expression in DISTRESS_EXPRESSIONS

    if obs.monitor_alarm and not obs.responded:
        reasons.append("モニターアラート発生中、かつ声かけに応答なし")
        return Assessment(Priority.URGENT, reasons)

    if distress_words:
        reasons.append(f"本人の申告に異常の訴え: {', '.join(distress_words)}")
        return Assessment(Priority.URGENT, reasons)

    if distressed_face and obs.monitor_alarm:
        reasons.append("モニターアラート発生中、かつ表情が平常と異なる")
        return Assessment(Priority.URGENT, reasons)

    if distressed_face:
        reasons.append("表情が平常と異なる（苦痛系のカテゴリ）")
        return Assessment(Priority.ATTENTION, reasons)

    if not obs.responded:
        reasons.append("声かけに応答なし")
        return Assessment(Priority.ATTENTION, reasons)

    if obs.monitor_alarm:
        reasons.append("モニターアラート発生中（本人は応答あり）")
        return Assessment(Priority.ATTENTION, reasons)

    return Assessment(Priority.NORMAL, ["平常と差異なし"])
