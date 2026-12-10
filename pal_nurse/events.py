"""Event logging.

Every check-in is written as one JSON line: what was observed, what
priority was assigned, why, and whether the nurse was notified. In this
domain the log is not bookkeeping; it is the evidence that lets humans
review, trust, and improve the system.
"""

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from pal_nurse.triage import Assessment, Observation


@dataclass
class Event:
    """One recorded check-in."""

    timestamp: str
    observation: dict
    priority: str
    reasons: list[str]
    notified: bool


class EventLog:
    """Append-only JSONL event log."""

    def __init__(self, path: Path) -> None:
        """Open (creating if needed) the log file at the given path."""
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self, obs: Observation, assessment: Assessment, notified: bool
    ) -> Event:
        """Append one event and return it."""
        event = Event(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            observation=asdict(obs),
            priority=assessment.priority.name,
            reasons=assessment.reasons,
            notified=notified,
        )
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
        return event
