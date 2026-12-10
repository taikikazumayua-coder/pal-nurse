"""The pal hardware boundary.

Everything that touches the robot goes through the `Pal` protocol, so the
monitoring logic can run (and be tested) with no hardware attached, in the
DevKit's dry-run spirit. `PalmimoPal` is the real adapter; it imports
palmimo_sdk lazily so this package works on any machine.
"""

from typing import Protocol

from pal_nurse.triage import Observation


class Pal(Protocol):
    """What the monitor needs from the robot body."""

    def look_at_patient(self) -> None:
        """Turn the face toward the patient."""
        ...

    def set_face(self, expression: str) -> None:
        """Show an expression category on the face display."""
        ...

    def speak(self, text: str) -> None:
        """Say a line to the patient."""
        ...

    def observe(self) -> Observation:
        """Capture one observation: expression category + patient's reply."""
        ...


class MockPal:
    """A scripted pal for dry runs and demos.

    Feeds a fixed sequence of observations, so the full loop
    (check-in -> assess -> notify -> log) can be exercised anywhere.
    """

    def __init__(self, script: list[Observation]) -> None:
        """Create a mock that returns the scripted observations in order."""
        self._script = list(script)
        self.spoken: list[str] = []

    def look_at_patient(self) -> None:
        """No-op in dry run."""

    def set_face(self, expression: str) -> None:
        """No-op in dry run."""

    def speak(self, text: str) -> None:
        """Record what would have been said instead of speaking."""
        self.spoken.append(text)

    def observe(self) -> Observation:
        """Return the next scripted observation (NORMAL when exhausted)."""
        if self._script:
            return self._script.pop(0)
        return Observation(expression="CALM", reply_text="大丈夫です")


class PalmimoPal:
    """The real Palmimo adapter (runs on the DevKit / its host only).

    Wiring plan, following the SDK's own companion-agent example
    (examples/agents/companion in Jizai-inc/palmimo-devkit):

    - The facade is `palmimo_sdk.Palmimo`; `connect()` is all-or-nothing
      across peripherals, so a session starts by confirming the unit is
      fully up before the monitor loop runs.
    - Speech in: `palmimo_sdk.MicStream` (16 kHz mono) -> Silero VAD ->
      the provider's transcription. The mic's useful range is ~1 m, which
      is why pal works at a bedside, one patient at a time.
    - Vision: a `capture` tool call returns a camera image, which the VLM
      describes. For pal-nurse the VLM is asked for ONE thing only: the
      patient's facial-expression category (CALM / PAIN / ...). It never
      asks for, and never records, a medical interpretation.
    - Speech out: the SDK's `say` tool (fire-and-forget TTS).
    - Face display and gaze go through the same AgentToolSet vocabulary
      the companion example uses.

    The exact call signatures are confirmed against the installed SDK on
    the machine (introspection first, per DEVSPACE.md). Until `observe()`
    is wired and verified there, it raises: guessing at a patient's state
    is not acceptable.
    """

    def __init__(self) -> None:
        """Connect to the robot through the SDK facade."""
        from palmimo_sdk import Palmimo  # Lazy: only present on the host.

        self._robot = Palmimo()

    def look_at_patient(self) -> None:
        """Aim the neck at the patient's usual position."""
        raise NotImplementedError("wire via AgentToolSet gaze/look on site")

    def set_face(self, expression: str) -> None:
        """Show an expression on the face display."""
        raise NotImplementedError("wire via AgentToolSet face tool on site")

    def speak(self, text: str) -> None:
        """Speak through the SDK's speaker backend."""
        raise NotImplementedError("wire via AgentToolSet say tool on site")

    def observe(self) -> Observation:
        """Capture a frame and a reply via the SDK's vision/speech layers.

        Raises:
            NotImplementedError: Always, until the vision/speech layers are
                wired and verified on the machine. The monitor must not run
                on hardware before this exists.
        """
        raise NotImplementedError(
            "vision/speech integration happens on the dev machine; see DEVSPACE.md"
        )
