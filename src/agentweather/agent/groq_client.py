"""Injected Groq explanation client with SDK-independent error handling."""

import os
from typing import Callable, Protocol

import groq


DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_TIMEOUT_SECONDS = 20.0


class ExplanationProvider(Protocol):
    """Minimal interface used by the explanation node."""

    def generate(self, prompt: str) -> str:
        """Return natural-language text derived from the supplied prompt."""


class GroqExplanationError(RuntimeError):
    """Controlled explanation failure that never exposes SDK details."""

    def __init__(self, category: str) -> None:
        super().__init__(category)
        self.category = category


class GroqExplanationClient:
    """Lazy Groq SDK wrapper for validated forecast explanations.

    ``openai/gpt-oss-120b`` is the default production model and can be
    overridden with the ``model`` constructor argument.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_GROQ_MODEL,
        timeout_seconds: float = DEFAULT_GROQ_TIMEOUT_SECONDS,
        sdk_factory: Callable[..., object] | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._sdk_factory = sdk_factory or groq.Groq
        self._client: object | None = None

    def generate(self, prompt: str) -> str:
        if not isinstance(self._api_key, str) or not self._api_key.strip():
            raise GroqExplanationError("missing_api_key")

        if not isinstance(prompt, str) or not prompt.strip():
            raise GroqExplanationError("invalid_prompt")

        if self._client is None:
            try:
                self._client = self._sdk_factory(
                    api_key=self._api_key,
                    timeout=self._timeout_seconds,
                    max_retries=0,
                )
            except Exception:
                raise GroqExplanationError("client_initialization_failure") from None

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Explain only the supplied forecasts. Never invent, modify, "
                            "recalculate, or replace numerical forecasts. Do not present "
                            "CAMS estimates as ground-station observations. Do not claim "
                            "certainty beyond the forecast. Return a concise, understandable "
                            "weather and air-quality explanation."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=500,
                timeout=self._timeout_seconds,
            )
        except groq.APITimeoutError:
            raise GroqExplanationError("timeout") from None
        except groq.APIConnectionError:
            raise GroqExplanationError("connection_failure") from None
        except groq.APIError:
            raise GroqExplanationError("api_failure") from None
        except Exception:
            raise GroqExplanationError("unexpected_provider_error") from None

        try:
            content = response.choices[0].message.content
        except Exception:
            raise GroqExplanationError("empty_response") from None

        if not isinstance(content, str) or not content.strip():
            raise GroqExplanationError("empty_response")

        return content.strip()
