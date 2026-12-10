"""Minimal OpenAI-compatible LLM client (stdlib only).

Used for exactly two narrow jobs:

- Expression classification: one camera frame in, ONE category word out.
  The model is never asked for a medical interpretation.
- Transcription: the patient's spoken reply (WAV) in, text out.

Configuration comes from the environment (set in the Portal's env
screen, never committed):

- ``SAKANA_API_KEY`` (or ``PAL_NURSE_API_KEY`` / ``OPENAI_API_KEY``):
  the API key.
- ``PAL_NURSE_API_BASE``: base URL, default ``https://api.sakana.ai/v1``
  (Sakana AI, OpenAI-compatible). Any OpenAI-compatible endpoint works.
- ``PAL_NURSE_VLM_MODEL``: default ``sakana-namazu``. NAMAZU accepts
  image input, so it can classify facial expressions.
- ``PAL_NURSE_STT_MODEL``: default ``whisper-1``. NAMAZU does NOT accept
  audio input, so with the Sakana endpoint transcription stays off
  (set this to an empty value to silence the attempts); point the base
  at an endpoint with a speech model to enable it.

Every call fails soft: an unreachable or incapable model returns None
and logs one line, so the monitor loop (and the robot's body) keeps
working when the brain cannot see or hear.
"""

import base64
import json
import os
import urllib.request
import uuid

EXPRESSION_CATEGORIES = (
    "CALM",
    "PAIN",
    "DISTRESSED",
    "CRYING",
    "SMILING",
    "SLEEPY",
    "NONE",
)

_EXPRESSION_PROMPT = (
    "この画像に写っている人物の表情を、次のカテゴリから1つだけ選んで、"
    "その単語だけを返してください（説明や句読点は付けないこと）: "
    + ", ".join(EXPRESSION_CATEGORIES)
    + "。NONEは顔が見えない場合です。これは医療判断ではなく、表情の分類です。"
)


class LlmConfig:
    """Resolved LLM endpoint settings."""

    def __init__(self) -> None:
        """Read settings from the environment."""
        self.api_key = (
            os.environ.get("PAL_NURSE_API_KEY")
            or os.environ.get("SAKANA_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        self.api_base = os.environ.get(
            "PAL_NURSE_API_BASE", "https://api.sakana.ai/v1"
        ).rstrip("/")
        self.vlm_model = os.environ.get("PAL_NURSE_VLM_MODEL", "sakana-namazu")
        self.stt_model = os.environ.get("PAL_NURSE_STT_MODEL", "whisper-1")

    @property
    def configured(self) -> bool:
        """Whether an API key is available."""
        return bool(self.api_key)


def _post_json(config: LlmConfig, path: str, payload: dict, timeout: float = 30.0):
    """POST JSON to the endpoint and return the parsed response."""
    request = urllib.request.Request(
        config.api_base + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def classify_expression(config: LlmConfig, jpeg: bytes) -> str | None:
    """Classify one camera frame into a facial-expression category.

    Returns:
        One of EXPRESSION_CATEGORIES, or None when the call failed or the
        answer named no known category.
    """
    data_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    payload = {
        "model": config.vlm_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _EXPRESSION_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        ],
        "max_tokens": 16,
    }
    try:
        result = _post_json(config, "/chat/completions", payload)
        text = result["choices"][0]["message"]["content"].strip().upper()
    except Exception as exc:  # The brain being down must not stop the body.
        print(f"[pal-nurse] expression classification failed: {exc}", flush=True)
        return None
    for category in EXPRESSION_CATEGORIES:
        if category in text:
            return category
    print(f"[pal-nurse] unrecognized expression answer: {text!r}", flush=True)
    return None


def transcribe(config: LlmConfig, wav: bytes, timeout: float = 30.0) -> str | None:
    """Transcribe a WAV reply (Japanese) to text.

    Returns:
        The transcript (possibly empty), or None when the call failed or
        no speech model is configured (empty PAL_NURSE_STT_MODEL).
    """
    if not config.stt_model:
        return None
    boundary = "palnurse" + uuid.uuid4().hex
    parts = []

    def field(name: str, value: str) -> None:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )

    field("model", config.stt_model)
    field("language", "ja")
    parts.append(
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="reply.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
        + wav
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    request = urllib.request.Request(
        config.api_base + "/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
        return str(result.get("text", "")).strip()
    except Exception as exc:
        print(
            f"[pal-nurse] transcription endpoint failed ({exc}); "
            "falling back to chat audio input",
            flush=True,
        )
    # Fallback for OpenAI-compatible endpoints without a transcription
    # route (e.g. Gemini's): send the audio as a chat input part.
    payload = {
        "model": config.stt_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "この音声をそのまま文字起こししてください。"
                            "文字起こしした文だけを返し、説明は付けないこと。"
                            "聞き取れなければ空で返してください。"
                        ),
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": base64.b64encode(wav).decode("ascii"),
                            "format": "wav",
                        },
                    },
                ],
            }
        ],
        "max_tokens": 200,
    }
    try:
        result = _post_json(config, "/chat/completions", payload, timeout=timeout)
        return str(result["choices"][0]["message"]["content"]).strip()
    except Exception as exc:
        print(f"[pal-nurse] transcription failed: {exc}", flush=True)
        return None
