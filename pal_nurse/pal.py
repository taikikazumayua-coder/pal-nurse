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


def _frame_to_jpeg(frame) -> bytes | None:
    """Encode a camera frame as JPEG bytes, tolerating common frame types."""
    if frame is None:
        return None
    if isinstance(frame, (bytes, bytearray)):
        return bytes(frame)
    try:  # numpy-style array (what HeadCamera returns with the vision extra)
        import cv2

        ok, buffer = cv2.imencode(".jpg", frame)
        return buffer.tobytes() if ok else None
    except Exception:
        pass
    try:  # PIL-style image
        import io

        buffer = io.BytesIO()
        frame.save(buffer, format="JPEG")
        return buffer.getvalue()
    except Exception:
        return None


class PalmimoPal:
    """The real Palmimo, fully wired (v1.0, the final form).

    Peripheral construction follows the SDK's own companion example:
    servo driver (probed first, per the teleop app), face display,
    speaker with the Piper TTS engine (Japanese), head camera, and the
    echo-cancelled microphone stream, all handed to the `Palmimo`
    facade; `connect()` is all-or-nothing across them.

    - `speak` nods once as an attention cue, then speaks for real and
      waits for the utterance to finish.
    - `observe` reads one camera frame and asks the configured model
      for a facial-expression CATEGORY only (never a medical reading),
      then records the patient's reply for `listen_seconds` and
      transcribes it. Model failures degrade to "no observation" with a
      log line; they never crash the loop.
    - `monitor_alarm` stays False: no bedside-monitor integration
      exists yet, and pal must not invent one.
    """

    def __init__(self, fps: int = 60, listen_seconds: float = 6.0) -> None:
        """Build the full peripheral set and connect the facade."""
        import time

        from palmimo_sdk import (
            DynamixelDriver,
            FaceDisplay,
            HeadCamera,
            MicStream,
            Palmimo,
            PiperEngine,
            Speaker,
            SpeakerConfig,
        )

        from pal_nurse.llm import LlmConfig

        self._llm = LlmConfig()
        if not self._llm.configured:
            print(
                "[pal-nurse] No LLM API key set: expression classification "
                "and transcription are disabled; body and voice still work. "
                "Set SAKANA_API_KEY in the Portal environment screen to "
                "enable the senses.",
                flush=True,
            )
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
        self._listen_seconds = listen_seconds
        self._camera = HeadCamera()
        self._mic = MicStream()
        self._robot = Palmimo(
            driver=driver,
            display=FaceDisplay(),
            speaker=Speaker(SpeakerConfig(lang="ja"), engine=PiperEngine()),
            camera=self._camera,
            mic=self._mic,
        )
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
        """Show an expression on the face display (best-effort)."""
        try:
            self._robot.set_expression(expression.lower())
        except Exception:
            pass

    def speak(self, text: str) -> None:
        """Nod as an attention cue, then speak and wait for the utterance."""
        self._robot.nod()
        self._step_for(1.2)
        self._robot.stop()
        handle = self._robot.say(text, lang="ja")
        if handle is not None:
            try:
                handle.join()
            except Exception:
                pass

    def observe(self) -> Observation:
        """Look at the patient and listen for a reply.

        The camera frame is classified into an expression category by
        the configured model; the microphone records one reply window,
        transcribed by the configured speech model. Either sense failing
        degrades to "unknown" rather than a guessed state.
        """
        from pal_nurse import llm

        expression: str | None = None
        if self._llm.configured:
            try:
                ok, frame = self._camera.read()
            except Exception as exc:
                print(f"[pal-nurse] camera read failed: {exc}", flush=True)
                ok, frame = False, None
            if ok:
                jpeg = _frame_to_jpeg(frame)
                if jpeg is not None:
                    category = llm.classify_expression(self._llm, jpeg)
                    if category and category != "NONE":
                        expression = category

        reply_text: str | None = None
        responded = True  # A capture failure must not read as "no response".
        try:
            wav = self._mic.record(self._listen_seconds)
        except Exception as exc:
            print(f"[pal-nurse] mic record failed: {exc}", flush=True)
            wav = None
        if wav and self._llm.configured:
            text = llm.transcribe(self._llm, wav)
            if text is not None:
                reply_text = text or None
                responded = bool(text)
        return Observation(
            expression=expression,
            reply_text=reply_text,
            responded=responded,
            monitor_alarm=False,
            notes="live observation (camera + microphone)",
        )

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
