"""FFS v3.1 LM Studio native-v1 Qwen adapter (explicit non-thinking).

This is a drop-in replacement for ffs/qwen.py. It retains the original
whole-document preflight, LocalQwen interface, and QwenReply contract.

LM Studio endpoint: POST /api/v1/chat
- Sends system instructions via system_prompt and the complete user document via input.
- Disables thinking with reasoning='off'.
- Sets store=False; never supplies previous_response_id (independent calls).
- Rejects thinking responses and possible output truncation rather than accepting
  invalid data as qualitative findings.

Caveat: native v1 chat currently documents no seed parameter. The configured
seed is recorded as *not enforced*; temperature/top_p ARE passed. The verified
local tokenizer may estimate slightly different counts from LM Studio/MLX;
actual usage is also logged for auditing.
"""
from __future__ import annotations
from collections.abc import Mapping

from dataclasses import dataclass
import json
from pathlib import Path
import time

import httpx

from .core import FFSValidationError, Project


class ContextOverflow(FFSValidationError):
    pass


class ModelNotConfigured(FFSValidationError):
    pass


@dataclass
class QwenReply:
    raw: str
    finish_reason: str | None
    usage: dict
    served_model: str | None
    duration_seconds: float
    response_id: str | None


class LocalQwen:
    def __init__(self, project: Project):
        self.config = project.cfg["model"]
        self._tokenizer = None
        self._tokenizer_info = None
        self._checked_server_model = False

    def _load_tokenizer(self):
        if self._tokenizer is not None:
            return self._tokenizer
        c = self.config
        if c["tokenizer_mode"] != "transformers_local":
            raise ModelNotConfigured("Architecture requires deployed Qwen tokenizer for token accounting")
        tokpath = Path(c["tokenizer_path"]).expanduser()
        if not tokpath.is_dir():
            raise ModelNotConfigured("Set model.tokenizer_path to the LOCAL Qwen tokenizer directory")
        try:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                str(tokpath), local_files_only=True, trust_remote_code=False
            )
        except Exception as e:
            raise ModelNotConfigured(f"Failed to load local tokenizer: {e}") from e
        self._tokenizer_info = {
            "mode": "transformers_local",
            "path": str(tokpath),
            "tokenizer_files": sorted(p.name for p in tokpath.iterdir() if p.is_file()),
        }
        return self._tokenizer

    def preflight(self, messages: list[dict], output_budget: int,
                  minimum_output_tokens: int = 0) -> dict:
        c = self.config
        if c["model_id"].startswith("SET_") or c["model_revision"].startswith("SET_"):
            raise ModelNotConfigured("Configure exact LM Studio model_id and model_revision before inference")
        if not c["context_verified"]:
            raise ModelNotConfigured("Verify the ACTUAL loaded LM Studio context and set context_verified: true")
        tok = self._load_tokenizer()
        if not callable(getattr(tok, "apply_chat_template", None)):
            raise ModelNotConfigured("Tokenizer has no Qwen chat template")
        self._check_messages(messages)
        try:
            ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        except Exception as e:
            raise ModelNotConfigured(f"Cannot count Qwen chat-template prompt tokens: {e}") from e
        token_ids = ids.get("input_ids") if isinstance(ids, Mapping) else ids
        if (not isinstance(token_ids, list) or
                any(not isinstance(i, int) for i in token_ids)):
            raise ModelNotConfigured("Tokenizer returned no flat input_ids for exact token accounting")
        input_tokens = len(token_ids)
        if output_budget < minimum_output_tokens:
            raise ContextOverflow(
                f"Output budget {output_budget} smaller than ID-coverage minimum {minimum_output_tokens}"
            )
        if input_tokens + output_budget + int(c["safety_margin_tokens"]) > int(c["max_context_tokens"]):
            raise ContextOverflow(
                f"Full prompt {input_tokens} + output {output_budget} + margin "
                f"{c['safety_margin_tokens']} exceeds context {c['max_context_tokens']}"
            )
        return {
            "input_tokens_exact": input_tokens,
            "output_budget": output_budget,
            "minimum_output_tokens": minimum_output_tokens,
            "verified_context_tokens": c["max_context_tokens"],
            "safety_margin_tokens": c["safety_margin_tokens"],
            "tokenizer": self._tokenizer_info,
            "counting_backend": "HF Qwen chat template; verify MLX correspondence in pilot",
        }

    @staticmethod
    def _check_messages(messages: list[dict]) -> tuple[str, str]:
        # No conversation history, foreign-speech context, or implicit prompts.
        if (not isinstance(messages, list) or len(messages) != 2 or
                [m.get("role") for m in messages] != ["system", "user"] or
                any(set(m) != {"role", "content"} or
                    not isinstance(m["content"], str) or not m["content"].strip()
                    for m in messages)):
            raise FFSValidationError("Expected exactly one SYSTEM prompt and one complete USER input")
        return messages[0]["content"], messages[1]["content"]

    def check_server(self) -> dict:
        c = self.config
        # Model listing is supported by the existing OpenAI-compatible endpoint.
        url = c["base_url"].rstrip("/") + "/models"
        try:
            with httpx.Client(timeout=15) as client:
                response = client.get(url)
                response.raise_for_status()
                models = response.json().get("data", [])
        except (httpx.HTTPError, ValueError) as e:
            raise ModelNotConfigured(f"LM Studio endpoint unavailable: {e}") from e
        names = [m.get("id", "") for m in models]
        if c["model_id"] not in names:
            raise ModelNotConfigured(
                f"Configured model absent from LM Studio /models: {c['model_id']!r}; available: {names}"
            )
        return {"endpoint": url, "model_ids": names, "selected_model": c["model_id"]}

    def minimum_partition_output_tokens(self, ids: list[str]) -> int:
        """Preserve original fail-closed lower bound for Phase 04 coverage."""
        tok = self._load_tokenizer()
        ids_only = json.dumps({"clusters": [], "singletons": ids}, ensure_ascii=False)
        return len(tok.encode(ids_only, add_special_tokens=False)) + max(128, len(ids) * 4)

    def generate(self, messages: list[dict], max_tokens: int) -> QwenReply:
        c = self.config
        system_prompt, user_input = self._check_messages(messages)
        if not self._checked_server_model:
            self.check_server()
            self._checked_server_model = True

        base = c["base_url"].rstrip("/")
        if not base.endswith("/v1"):
            raise ModelNotConfigured("model.base_url must be the LM Studio OpenAI base ending in /v1")
        url = base[:-3] + "/api/v1/chat"  # /v1 -> /api/v1/chat, same host/port
        payload = {
            "model": c["model_id"],
            "system_prompt": system_prompt,
            "input": user_input,
            "reasoning": "off",  # Tested by user: reasoning_output_tokens == 0.
            "temperature": c["temperature"],
            "top_p": c["top_p"],
            "max_output_tokens": int(max_tokens),
            "stream": False,
            "store": False,  # Separate fresh speech/level inference; no stateful continuation.
        }
        started = time.monotonic()
        try:
            with httpx.Client(timeout=float(c["timeout_seconds"])) as client:
                resp = client.post(url, json=payload)
                if resp.is_error:
                    raise FFSValidationError(
                        f"LM Studio native API HTTP {resp.status_code} at {url}: {resp.text[:1800]}"
                    )
                result = resp.json()
        except httpx.HTTPError as e:
            raise FFSValidationError(f"LM Studio native API connection error: {e}") from e
        except ValueError as e:
            raise FFSValidationError(f"LM Studio returned invalid response JSON: {e}") from e
        duration = time.monotonic() - started
        if not isinstance(result, dict):
            raise FFSValidationError("Native API response must be an object")

        served = result.get("model_instance_id")
        if served != c["model_id"]:
            raise FFSValidationError(
                f"Served model instance {served!r} does not match configured Qwen {c['model_id']!r}"
            )
        stats = result.get("stats")
        if not isinstance(stats, dict):
            raise FFSValidationError("Native API missing stats: cannot verify thinking-off or completeness")
        reasoning_tokens = stats.get("reasoning_output_tokens")
        if (isinstance(reasoning_tokens, bool) or not isinstance(reasoning_tokens, (int, float)) or
                reasoning_tokens != 0):
            raise FFSValidationError(
                f"reasoning=off was NOT confirmed: reasoning_output_tokens={reasoning_tokens!r}"
            )

        output = result.get("output")
        if (not isinstance(output, list) or len(output) != 1 or
                not isinstance(output[0], dict) or output[0].get("type") != "message" or
                not isinstance(output[0].get("content"), str) or
                not output[0]["content"].strip()):
            raise FFSValidationError(f"Expected exactly one final message output: {str(output)[:800]}")
        answer = output[0]["content"]

        generated = stats.get("total_output_tokens")
        if (isinstance(generated, bool) or not isinstance(generated, int) or generated < 0):
            raise FFSValidationError("Native API did not report a valid total_output_tokens count")
        # Native API omits finish_reason. Conservatively reject when output budget
        # is exhausted, even when it *might* have finished on the last token.
        finish_reason = "length" if generated >= int(max_tokens) else "stop"

        usage = {
            "input_tokens": stats.get("input_tokens"),
            "total_output_tokens": generated,
            "reasoning_output_tokens": reasoning_tokens,
            "tokens_per_second": stats.get("tokens_per_second"),
            "time_to_first_token_seconds": stats.get("time_to_first_token_seconds"),
            "model_load_time_seconds": stats.get("model_load_time_seconds"),
            "requested_seed": c.get("seed"),
            "seed_enforced_by_native_api": False,
            "reasoning_setting": "off",
            "endpoint": "/api/v1/chat",
        }
        return QwenReply(
            raw=answer, finish_reason=finish_reason, usage=usage,
            served_model=served, duration_seconds=duration,
            response_id=result.get("response_id"),
        )
