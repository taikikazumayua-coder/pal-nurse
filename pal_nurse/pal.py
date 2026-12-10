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
    """The real Palmimo body (runs on the DevKit / its host only).

    v0.2 scope: MOTION ONLY, following the official teleop app's wiring
    (palmimo-apps/teleop): probe a `DynamixelDriver`, hand it to the
    `Palmimo` facade, `connect()`, and drive motions through a `step()`
    loop. The face display and speaker are not attached yet, so
    `set_face` is best-effort and `speak` is performed as a nod + wave
    gesture until the speaker wiring lands. `observe()` still raises:
    the senses (camera/microphone) are the next step, and guessing at a
    patient's state is not acceptable. Use `BodyPal` to pair this body
    with scripted senses.
    """

    def __init__(self, fps: int = 60) -> None:
        """Probe the servo bus and connect the facade to it."""
        import time

        from palmimo_sdk import DynamixelDriver, Palmimo

        driver = None
        for attempt in range(3):
            probe = DynamixelDriver(port=None)
            try:
                probe.connect()
                probe.disconnect()
                driver = DynamixelDriver(port=None)
                break
            except Exception:
                if attempt < 2:
                    time.sleep(1.0)
        if driver is None:
            raise RuntimeError("servo bus not available after 3 probe attempts")
        self._fps = fps
        self._robot = Palmimo(driver=driver)
        self._robot.connect()

    def _step_for(self, seconds: float) -> None:
        """Advance the control loop for the given duration."""
        import time

        frames = max(1, int(seconds * self._fps))
        frame_dt = 1.0 / self._fps
        for _ in range(frames):
            started = time.monotonic()
            self._robot.step()
            elapsed = time.monotonic() - started
            if elapsed < frame_dt:
                time.sleep(frame_dt - elapsed)

    def look_at_patient(self) -> None:
        """Aim the neck at the patient's usual position (center)."""
        self._robot.look(pitch=0.0, yaw=0.0)
        self._step_for(0.5)

    def set_face(self, expression: str) -> None:
        """Best-effort face expression (display wiring is not attached yet)."""
        try:
            self._robot.set_expression(expression.lower())
        except Exception:
            pass  # No display attached in v0.2; motion is the deliverable.

    def speak(self, text: str) -> None:
        """Perform the check-in as a nod + wave (speaker lands next)."""
        self._robot.nod()
        self._step_for(1.5)
        self._robot.wave()
        self._step_for(2.0)
        self._robot.stop()
        self._step_for(0.5)

    def observe(self) -> Observation:
        """Not wired in v0.2: the senses are the next step."""
        raise NotImplementedError("senses (camera/mic) are the next step")

    def close(self) -> None:
        """Stop, settle, and park the robot."""
        try:
            self._robot.stop()
            self._step_for(1.0)
        finally:
            self._robot.disconnect()


class BodyPal:
    """A real body with scripted senses, for on-device motion tests.

    Body actions (look, face, speak-as-gesture) go to the real robot;
    observations come from a `MockPal` script, so the monitor loop runs
    end to end on hardware before the camera/microphone are wired.
    """

    def __init__(self, body: PalmimoPal, senses: MockPal) -> None:
        """Pair a real body with scripted observations."""
        self._body = body
        self._senses = senses

    def look_at_patient(self) -> None:
        """Turn the real robot toward the patient."""
        self._body.look_at_patient()

    def set_face(self, expression: str) -> None:
        """Show an expression on the real robot (best-effort in v0.2)."""
        self._body.set_face(expression)

    def speak(self, text: str) -> None:
        """Perform the check-in gesture on the real robot."""
        self._body.speak(text)

    def observe(self) -> Observation:
        """Return the next scripted observation."""
        return self._senses.observe()

    def close(self) -> None:
        """Park the real robot."""
        self._body.close()
