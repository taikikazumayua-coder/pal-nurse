"""The monitoring loop: check in, notice, assess, convey, log.

One cycle is:
    1. pal turns to the patient and asks how they are.
    2. pal observes (expression category, the patient's own words).
    3. The rule-based triage assigns a priority, with reasons.
    4. ATTENTION and URGENT results are conveyed to the nurse.
    5. Everything is written to the event log, including NORMAL cycles.

pal does not diagnose, does not read monitor values, and does not act on
the patient. Final judgment belongs to the nurse and the doctor.
"""

import time

from pal_nurse.events import EventLog
from pal_nurse.notify import Notifier
from pal_nurse.pal import Pal
from pal_nurse.triage import assess

CHECK_IN_LINE = "変わりはないですか。つらいところはありませんか。"


class Monitor:
    """Runs check-in cycles against one patient position."""

    def __init__(
        self, pal: Pal, notifier: Notifier, log: EventLog, interval_sec: float = 300.0
    ) -> None:
        """Wire the body, the notifier, and the log together."""
        self._pal = pal
        self._notifier = notifier
        self._log = log
        self._interval = interval_sec

    def run_cycle(self) -> None:
        """Run one check-in cycle and log its outcome."""
        self._pal.look_at_patient()
        self._pal.set_face("HAPPY")
        self._pal.speak(CHECK_IN_LINE)
        obs = self._pal.observe()
        assessment = assess(obs)
        notified = self._notifier.notify(obs, assessment)
        self._log.record(obs, assessment, notified)

    def run(self, cycles: int | None = None) -> None:
        """Run cycles forever, or a fixed number when cycles is given."""
        done = 0
        while cycles is None or done < cycles:
            self.run_cycle()
            done += 1
            if cycles is None or done < cycles:
                time.sleep(self._interval)
