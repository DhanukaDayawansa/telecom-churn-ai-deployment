
import json
import os
import time
from pathlib import Path

import httpx

from google import genai
from google.genai import types

from foundation_model.schemas import CustomerContext

from foundation_model.prompts import (
    SYSTEM_PROMPT,
    build_retention_prompt,
)


CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "config"
    / "foundation_model.json"
)


class FoundationModelError(RuntimeError):
    pass


class GeminiClient:

    def __init__(self):

        with CONFIG_PATH.open(
            "r", encoding="utf-8"
        ) as file:
            self.config = json.load(file)

        self.model_name = self.config["model_name"]

        key_variable = self.config[
            "api_key_environment_variable"
        ]

        api_key = os.getenv(key_variable)

        if not api_key:
            raise FoundationModelError(
                "Gemini API key is not configured."
            )

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(
                    self.config["timeout_seconds"] * 1000
                )
            )
        )

    def generate(
        self,
        context: CustomerContext,
    ) -> dict:

        prompt = build_retention_prompt(context)

        generation_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self.config["temperature"],
            max_output_tokens=self.config[
                "max_output_tokens"
            ],
            response_mime_type=self.config[
                "response_mime_type"
            ],
        )

        # JSON-mode generation is used instead of native
        # response_schema enforcement because the selected
        # Gemini API rejects additional_properties.
        #
        # Strict Pydantic validation and safety checks
        # are performed by the retention service before
        # any recommendation is returned to the user.

        max_attempts = (
            self.config["max_retries"] + 1
        )

        start = time.perf_counter()

        for attempt in range(1, max_attempts + 1):

            try:

                response = (
                    self.client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config=generation_config,
                    )
                )

                if not response.text:
                    raise FoundationModelError(
                        "Empty foundation model response."
                    )

                if not response.text.strip():
                    raise FoundationModelError(
                        "Blank foundation model response."
                    )

                elapsed = time.perf_counter() - start

                return {
                    "model": self.model_name,
                    "provider": "Google Gemini",
                    "raw_output": response.text,
                    "response_time_seconds": round(
                        elapsed, 3
                    ),
                    "attempts": attempt,
                }

            except Exception as exc:

                status_code = getattr(
                    exc, "code", None
                )

                retryable = (
                    status_code in (
                        408, 429, 500, 502, 503, 504
                    )
                    or isinstance(
                        exc,
                        (
                            TimeoutError,
                            ConnectionError,
                            httpx.TimeoutException,
                            httpx.NetworkError,
                        )
                    )
                )

                if (
                    not retryable
                    or attempt == max_attempts
                ):

                    error_type = type(exc).__name__

                    safe_code = (
                        status_code
                        if isinstance(status_code, int)
                        else "N/A"
                    )

                    raise FoundationModelError(
                        "Foundation model generation failed. "
                        f"Error type: {error_type}. "
                        f"Status code: {safe_code}."
                    ) from None

                time.sleep(
                    min(2 ** (attempt - 1), 4)
                )

        raise FoundationModelError(
            "Foundation model attempts exhausted."
        )
