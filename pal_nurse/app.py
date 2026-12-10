"""App entry point: the form Palmimo Portal installs and launches.

Today this runs the monitor loop in dry-run (scripted observations, no
hardware), so the full path install -> launch -> log can be verified on a
device before any peripheral is wired. When `PalmimoPal.observe()` is
connected on the machine, the same entry point runs the real loop; the
triage, notify, and log layers do not change.
"""

import argparse
from pathlib import Path

from pal_nurse.events import EventLog
from pal_nurse.monitor import Monitor
from pal_nurse.notify import ConsoleNotifier
from pal_nurse.pal import BodyPal, MockPal, PalmimoPal
from pal_nurse.triage import Observation

# The four verification scenarios, cycled until stopped.
SCENARIO_CYCLE: list[Observation] = [
    Observation(expression="CALM", reply_text="大丈夫です"),
    Observation(expression="PAIN", reply_text="大丈夫です"),
    Observation(expression="CALM", reply_text="胸が痛いです"),
    Observation(expression=None, reply_text="", responded=False, monitor_alarm=True),
]


def main() -> None:
    """Run the monitor loop (dry-run) with the given pacing."""
    parser = argparse.ArgumentParser(prog="pal-nurse")
    parser.add_argument(
        "--interval",
        type=int,
        default=10,
        help="Seconds between check-in cycles (default 10 for demos).",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=0,
        help="Stop after this many cycles; 0 runs until stopped.",
    )
    parser.add_argument(
        "--hardware",
        action="store_true",
        help="Drive the real robot body (motion only in v0.2; senses stay scripted).",
    )
    args = parser.parse_args()

    script = SCENARIO_CYCLE * (args.cycles // len(SCENARIO_CYCLE) + 1)
    senses = MockPal(script[: args.cycles] if args.cycles else SCENARIO_CYCLE * 1000)
    pal: MockPal | BodyPal = (
        BodyPal(PalmimoPal(), senses) if args.hardware else senses
    )
    log = EventLog(Path("logs/events.jsonl"))
    monitor = Monitor(pal, ConsoleNotifier(), log, interval_sec=float(args.interval))
    try:
        monitor.run(cycles=args.cycles if args.cycles else None)
    finally:
        if isinstance(pal, BodyPal):
            pal.close()


if __name__ == "__main__":
    main()
