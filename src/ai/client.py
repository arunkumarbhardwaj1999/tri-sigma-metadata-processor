"""Thin wrapper around the OpenAI SDK: client construction + retry policy.
Prompt content and response parsing live in interpreter.py, not here.
"""

import os
import time

from openai import OpenAI


def get_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY not set. Add it to a .env file or environment variable."
        )
    return OpenAI(api_key=api_key)


def call_with_retry(fn, max_retries: int = 3, backoff_seconds: float = 2.0):
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - deliberately broad, we retry any transient failure
            last_error = e
            if attempt < max_retries:
                time.sleep(backoff_seconds * attempt)
    raise last_error
