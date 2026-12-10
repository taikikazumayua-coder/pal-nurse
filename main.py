"""Demo entry point: four scripted night-shift scenarios, fully dry-run.

Run:
    python3 main.py            (or `uv run python main.py` on the DevKit host)

Scenarios:
    1. A calm patient (NORMAL, log only).
    2. A patient whose face differs from usual (ATTENTION).
    3. A patient who says it hurts (URGENT, in their own words).
    4. A monitor alarm with no reply to pal's check-in (URGENT).
"""

from pathlib import Path

from pal_nurse.events import EventLog
from pal_nurse.monitor import Monitor
from pal_nurse.notify import ConsoleNotifier
from pal_nurse.pal import MockPal
from pal_nurse.triage import Observation

SCENARIOS: list[tuple[str, Observation]] = [
    ("平常", Observation(expression="CALM", reply_text="大丈夫です")),
    ("表情が平常と異なる", Observation(expression="PAIN", reply_text="大丈夫です")),
    ("本人が痛みを申告", Observation(expression="CALM", reply_text="胸が痛いです")),
    (
        "アラート＋無応答",
        Observation(expression=None, reply_text="", responded=False, monitor_alarm=True),
    ),
]


def main() -> None:
    """Run the four scenarios through the real monitor loop."""
    pal = MockPal([obs for _, obs in SCENARIOS])
    log = EventLog(Path("logs/events.jsonl"))
    monitor = Monitor(pal, ConsoleNotifier(), log, interval_sec=0)

    for name, _ in SCENARIOS:
        print(f"--- シナリオ: {name} ---")
        monitor.run_cycle()
    print("完了。記録: logs/events.jsonl")


if __name__ == "__main__":
    main()
