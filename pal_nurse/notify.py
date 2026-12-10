"""Notification to the nurse.

The notifier is a boundary like the hardware: the prototype prints to the
console, but the same interface can later drive a nurse-call system, a
dashboard, or a pager. pal conveys; it never acts on the patient.
"""

from typing import Protocol

from pal_nurse.triage import Assessment, Observation, Priority


class Notifier(Protocol):
    """Where assessments go when a human needs to know."""

    def notify(self, obs: Observation, assessment: Assessment) -> bool:
        """Deliver the assessment. Returns True when delivered."""
        ...


class ConsoleNotifier:
    """Prints notifications, separated by priority."""

    def notify(self, obs: Observation, assessment: Assessment) -> bool:
        """Print ATTENTION and URGENT assessments; stay silent on NORMAL."""
        if assessment.priority is Priority.NORMAL:
            return False
        level = "緊急" if assessment.priority is Priority.URGENT else "注意"
        print(f"  [看護師へ通知・{level}] 理由: {'; '.join(assessment.reasons)}")
        if obs.reply_text:
            print(f"    本人の言葉: 「{obs.reply_text}」")
        return True
