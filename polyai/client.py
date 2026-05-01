from __future__ import annotations

import os
import time
import logging
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("polyai")

from openai import (
    RateLimitError,
    AuthenticationError,
    BadRequestError,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
)

from .exceptions import NoCapacityError, NoProvidersConfigured, ProviderError
from .providers import PROVIDER_CLASSES, NormalizedResponse
from .router import Router, RoutingDecision
from .tokenizer import estimate_tokens
from .tracker import RateLimitTracker


class PolyAI:
    """
    Unified LLM client that routes requests across multiple free providers.

    Python usage:
        from polyai import PolyAI
        ai = PolyAI(groq="gsk_...", cerebras="csk_...")
        response = ai.chat(messages=[{"role": "user", "content": "Hello"}])
        print(response.content)

    From .env:
        ai = PolyAI.from_env()

    All providers are optional — missing keys are simply skipped.
    Router automatically avoids providers that are rate-limited.
    """

    # Max seconds we'll hold (sleep) a request waiting for a provider window to clear.
    # Router only suggests waits shorter than its SHORT_WAIT_THRESHOLD (30s).
    # This is the full per-request hold budget. Longer waits become
    # NoCapacityError with reset details.
    MAX_HOLD_SECONDS = 30.0

    def __init__(self, state_file: Optional[Path] = None, **api_keys: str):
        if not api_keys:
            raise NoProvidersConfigured("Pass at least one API key, e.g. PolyAI(groq='gsk_...')")

        self._providers: dict = {}
        for name, key in api_keys.items():
            if key and name in PROVIDER_CLASSES:
                self._providers[name] = PROVIDER_CLASSES[name](api_key=key)

        if not self._providers:
            raise NoProvidersConfigured(
                f"No recognised providers. Valid names: {list(PROVIDER_CLASSES.keys())}"
            )

        self._tracker = RateLimitTracker(state_file=state_file)
        self._router = Router(self._providers, self._tracker)

    # ------------------------------------------------------------------ #
    # Factory — load keys from .env
    # ------------------------------------------------------------------ #

    @classmethod
    def from_env(cls, env_file: Optional[str] = None) -> "PolyAI":
        if env_file or Path(".env").exists():
            cls._load_dotenv(env_file or ".env")

        keys = {}
        for name, provider_cls in PROVIDER_CLASSES.items():
            env_var = getattr(provider_cls, "env_var", None) or f"{name.upper()}_API_KEY"
            if os.environ.get(env_var):
                keys[name] = os.environ[env_var]
        return cls(**keys)

    # ------------------------------------------------------------------ #
    # Core chat
    # ------------------------------------------------------------------ #

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list] = None,
        prefer: str = "auto",
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> NormalizedResponse:
        """
        Send a chat request. Returns NormalizedResponse — same shape always,
        regardless of which provider answered.

        Args:
            messages:   OpenAI-format messages list.
            tools:      Function/tool definitions. Presence routes to best tool-caller.
            prefer:     "auto" | "speed" | "quality"
            model:      Override auto-selected model (optional).
            max_tokens: Max response tokens. If None, provider decides naturally.

        Returns:
            NormalizedResponse with fields:
                .content        → str text reply
                .tool_calls     → list[ToolCall]  (name, arguments, id)
                .finish_reason  → "stop" | "tool_calls" | "length"
                .provider       → which provider answered
                .model          → which model was used
                .input_tokens   → from actual API response
                .output_tokens  → from actual API response
                .total_tokens   → from actual API response
                .raw            → original SDK response object
        """
        # For routing: estimate output budget. When max_tokens is None,
        # assume model will use natural length (estimated 4K for planning).
        estimated_output = max_tokens if max_tokens is not None else 4096
        token_count  = estimate_tokens(messages) + estimated_output
        excluded:     set[str]        = set()
        skip_reasons: dict[str, str]  = {}

        # Max iterations = all providers * 2 (allows one retry per provider after a hold)
        max_attempts = len(self._providers) * 2 + 4

        for _ in range(max_attempts):

            # ── 1. Ask router: best provider + how long to wait ────────────
            try:
                decision: RoutingDecision = self._router.pick(
                    token_count=token_count,
                    has_tools=bool(tools),
                    prefer=prefer,
                    exclude=excluded,
                )
            except NoCapacityError as exc:
                merged_reasons = {**getattr(exc, "skip_reasons", {}), **skip_reasons}
                raise NoCapacityError(
                    self._build_no_capacity_message(merged_reasons, token_count),
                    skip_reasons=merged_reasons,
                    token_count=token_count,
                )

            provider = decision.provider

            # ── 2. Hold if the router says to wait ─────────────────────────
            if decision.wait_seconds > 0:
                if decision.wait_seconds > self.MAX_HOLD_SECONDS:
                    reason = (
                        f"capacity resets in {decision.wait_seconds:.1f}s, "
                        f"beyond max hold {self.MAX_HOLD_SECONDS:.0f}s"
                    )
                    skip_reasons[provider.name] = reason
                    self._tracker.record_failure(provider.name, reason)
                    excluded.add(provider.name)
                    continue
                log.info(
                    "polyai: holding %.1fs for %s — %s",
                    decision.wait_seconds, provider.name, decision.reason,
                )
                time.sleep(decision.wait_seconds)

            # ── 3. Call the provider ───────────────────────────────────────
            try:
                # Only pass max_tokens if explicitly set; otherwise let provider decide
                call_kwargs = {"messages": messages, "model": model, "tools": tools, **kwargs}
                if max_tokens is not None:
                    call_kwargs["max_tokens"] = max_tokens
                
                response: NormalizedResponse = provider.chat(**call_kwargs)

                # ── 4. Detect silent failure (HTTP 200 but nothing usable) ───
                if response.content is None and not response.tool_calls:
                    fr = response.finish_reason

                    if fr == "length":
                        # Output was truncated at token limit
                        if max_tokens is not None:
                            # User explicitly set max_tokens too low
                            reason = (
                                f"empty output: max_tokens={max_tokens} too small "
                                f"(model used all {max_tokens} tokens on internal reasoning). "
                                "Increase max_tokens for this request."
                            )
                        else:
                            # Model hit its natural limit (no explicit max_tokens)
                            reason = (
                                f"model reached its natural length limit. "
                                "Response was truncated. Consider passing explicit max_tokens "
                                "or requesting a summary."
                            )
                        log.warning("polyai: %s %s", provider.name, reason)
                        skip_reasons[provider.name] = reason
                        self._tracker.record_failure(provider.name, reason)
                        excluded.add(provider.name)
                        # Don't mark daily exhausted — quota is fine
                    else:
                        # finish_reason is 'stop' or unknown but content is None
                        # → likely silent quota exhaustion or model refused
                        reason = (
                            f"empty response (finish_reason='{fr}'). "
                            "Daily quota likely exhausted or request was refused."
                        )
                        log.warning("polyai: %s %s — trying next provider", provider.name, reason)
                        skip_reasons[provider.name] = reason
                        self._tracker.record_failure(provider.name, reason)
                        self._tracker.mark_exhausted_for_day(provider.name, provider.limits)
                        excluded.add(provider.name)
                    continue

                # ── 5. Success — record actual tokens from API response ────
                self._tracker.record(provider.name, response.total_tokens or token_count)
                log.info(
                    "polyai: served by %s (%s) | in=%d out=%d | waited=%.1fs",
                    provider.name, provider.default_model,
                    response.input_tokens, response.output_tokens,
                    decision.wait_seconds,
                )
                return response

            # ── 6. Every exception is an actionable data point ─────────────

            except RateLimitError as exc:
                err_lower = str(exc).lower()
                if any(w in err_lower for w in ("month", "monthly")):
                    reason = "monthly quota exhausted"
                    self._tracker.mark_exhausted_for_month(provider.name, provider.limits)
                elif any(w in err_lower for w in ("day", "daily", "24h", "quota")):
                    reason = "daily quota exhausted"
                    self._tracker.mark_exhausted_for_day(provider.name, provider.limits)
                elif "token" in err_lower:
                    reason = "tokens-per-minute limit hit"
                    self._tracker.mark_limited(provider.name)
                else:
                    reason = "requests-per-minute limit hit"
                    self._tracker.mark_limited(provider.name)
                log.warning("polyai: %s rate-limited (%s)", provider.name, reason)
                skip_reasons[provider.name] = reason
                self._tracker.record_failure(provider.name, reason)
                excluded.add(provider.name)
                # Do NOT add to excluded permanently — minute limits clear,
                # so the router can re-pick this provider after a hold.
                # Mark it in skip_reasons so we track it, but remove from
                # excluded after the first exclusion so the router can
                # suggest a hold for it on the next round.
                if "minute" in reason or "per-minute" in reason:
                    excluded.discard(provider.name)

            except AuthenticationError:
                reason = "authentication failed (key invalid or expired)"
                log.error("polyai: %s auth error — removing from pool", provider.name)
                skip_reasons[provider.name] = reason
                self._tracker.record_failure(provider.name, reason)
                excluded.add(provider.name)
                self._tracker.mark_exhausted_for_day(provider.name, provider.limits)

            except BadRequestError as exc:
                err_lower = str(exc).lower()
                if any(w in err_lower for w in ("context", "token", "length", "too large", "maximum")):
                    reason = f"context window exceeded (estimated {token_count} tokens)"
                    log.warning("polyai: %s context too small for this request", provider.name)
                    skip_reasons[provider.name] = reason
                    self._tracker.record_failure(provider.name, reason)
                    excluded.add(provider.name)
                else:
                    raise ProviderError(provider.name, str(exc)) from exc

            except (APIConnectionError, APITimeoutError) as exc:
                reason = f"network error ({type(exc).__name__})"
                log.warning("polyai: %s %s — skipping", provider.name, reason)
                skip_reasons[provider.name] = reason
                self._tracker.record_failure(provider.name, reason)
                excluded.add(provider.name)

            except InternalServerError:
                reason = "provider 500 internal server error"
                log.warning("polyai: %s returned 500 — skipping", provider.name)
                skip_reasons[provider.name] = reason
                self._tracker.record_failure(provider.name, reason)
                excluded.add(provider.name)

            except Exception as exc:
                reason = f"unexpected error: {type(exc).__name__}: {exc}"
                log.error("polyai: %s %s", provider.name, reason)
                skip_reasons[provider.name] = reason
                self._tracker.record_failure(provider.name, reason)
                excluded.add(provider.name)

        raise NoCapacityError(
            self._build_no_capacity_message(skip_reasons, token_count),
            skip_reasons=skip_reasons,
            token_count=token_count,
        )

    def _build_no_capacity_message(self, skip_reasons: dict[str, str], token_count: int) -> str:
        lines = [
            f"Request blocked ({token_count} estimated planned tokens: input + max output).",
            "All providers were skipped:",
        ]
        if skip_reasons:
            for provider, reason in skip_reasons.items():
                lines.append(f"  [{provider}] {reason}")
        else:
            lines.append("  [router] no configured provider had usable capacity")

        # Actionable suggestions based on what failed
        suggestions = []
        reasons_combined = " ".join(skip_reasons.values()).lower()

        if "daily quota exhausted" in reasons_combined:
            status = self._tracker.status(providers=self._providers)
            resets = next(iter(status.values()), {}).get("resets_in", {})
            day_reset = resets.get("day", "midnight")
            suggestions.append(
                f"Daily quota hit. Quotas reset in {day_reset}. "
                "Add more provider keys (SambaNova, Mistral, DeepSeek) to extend capacity."
            )

        if "monthly quota exhausted" in reasons_combined:
            suggestions.append(
                "Monthly quota hit. Consider upgrading to a paid tier or rotating in a new provider."
            )

        if "per-minute" in reasons_combined or "rate limited" in reasons_combined:
            suggestions.append(
                "Per-minute rate limit hit. Wait ~60s and retry, or call ai.status() to see reset times."
            )

        if "beyond max hold" in reasons_combined or "resets in" in reasons_combined:
            suggestions.append(
                f"Nearest reset is outside the {self.MAX_HOLD_SECONDS:.0f}s hold budget. "
                "Retry after the reported reset or add another provider key."
            )

        if "authentication" in reasons_combined:
            suggestions.append(
                "One or more API keys are invalid. Regenerate keys at the provider console."
            )

        if "context window" in reasons_combined:
            suggestions.append(
                f"Request is too long ({token_count} planned tokens) for all available providers. "
                "Add Gemini (1M context) or reduce input size."
            )

        if "network" in reasons_combined or "500" in reasons_combined:
            suggestions.append("Provider outage or network error. Retry in a few seconds.")

        if not suggestions:
            suggestions.append(
                "Add more provider API keys to increase capacity: "
                "SambaNova, Mistral, DeepSeek, Together, Fireworks."
            )

        lines.append("")
        lines.append("Suggested actions:")
        for s in suggestions:
            lines.append(f"  -> {s}")
        lines.append("")
        lines.append("Run ai.status() to see remaining quotas and exact reset times.")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Utility
    # ------------------------------------------------------------------ #

    def status(self) -> dict:
        """
        Remaining capacity for every limit each provider declared.

        Example:
        {
          "groq": {
            "used":      {"rpm": 3, "tpm": 450, "rpd": 42},
            "remaining": {"rpm": 57, "tpm": 5550, "rpd": 14358},
            "resets_in": {"minute": "47s", "day": "6h 22m", "month": "29 days"}
          },
          "cerebras": {
            "used":      {"tpd": 84000},
            "remaining": {"rpm": 30, "tpm": 60000, "tpd": 916000, "rpd": 14280},
            "resets_in": {"minute": "47s", "day": "6h 22m", "month": "29 days"}
          }
        }
        """
        return self._tracker.status(providers=self._providers)

    def capacity(
        self,
        messages: Optional[list[dict[str, Any]]] = None,
        token_count: Optional[int] = None,
        tools: Optional[list] = None,
        prefer: str = "auto",
        max_tokens: int = 1024,
    ) -> dict:
        """
        Deterministic routing/capacity snapshot for a prospective request.

        Use this to answer "can PolyAI serve this now, should it hold, or do I
        need more provider keys?" without making an API call. When messages
        are passed, capacity reserves estimated input tokens plus max_tokens.
        """
        if token_count is None:
            if messages is None:
                raise ValueError("Pass messages or token_count")
            input_tokens = estimate_tokens(messages)
            token_count = input_tokens + max_tokens
        else:
            input_tokens = token_count

        status = self.status()
        aggregate_remaining = {
            "rpm": 0,
            "tpm": 0,
            "rph": 0,
            "tph": 0,
            "rpd": 0,
            "tpd": 0,
            "tpm_monthly": 0,
        }
        provider_rows = {}
        for name, provider in self._providers.items():
            row = status.get(name, {})
            remaining = row.get("remaining", {})
            fits_context = provider.context_window >= token_count
            details = self._tracker.capacity_details(name, token_count, provider.limits)
            provider_rows[name] = {
                "model": provider.default_model,
                "context_window": provider.context_window,
                "fits_context": fits_context,
                "capacity": details,
                "remaining": remaining,
                "resets_in": row.get("resets_in", {}),
                "reset_seconds": row.get("reset_seconds", {}),
            }
            if fits_context:
                for key in aggregate_remaining:
                    aggregate_remaining[key] += remaining.get(key, 0)

        try:
            decision = self._router.pick(
                token_count=token_count,
                has_tools=bool(tools),
                prefer=prefer,
            )
            route = {
                "can_route": True,
                "provider": decision.provider.name,
                "model": decision.provider.default_model,
                "wait_seconds": decision.wait_seconds,
                "reason": decision.reason,
            }
        except NoCapacityError as exc:
            route = {
                "can_route": False,
                "skip_reasons": getattr(exc, "skip_reasons", {}),
                "reason": str(exc),
            }

        return {
            "input_token_count": input_tokens,
            "planned_token_count": token_count,
            "max_hold_seconds": self.MAX_HOLD_SECONDS,
            "route": route,
            "aggregate_remaining": {
                k: v for k, v in aggregate_remaining.items() if v > 0
            },
            "providers": provider_rows,
        }

    def available_providers(self) -> list[str]:
        return list(self._providers.keys())

    def add_provider(self, name: str, api_key: str) -> None:
        """Add or replace a provider at runtime — no restart needed."""
        if name not in PROVIDER_CLASSES:
            raise ValueError(
                f"Unknown provider '{name}'. "
                f"Drop a file in providers/ to register one. "
                f"Currently known: {list(PROVIDER_CLASSES.keys())}"
            )
        self._providers[name] = PROVIDER_CLASSES[name](api_key=api_key)
        self._router = Router(self._providers, self._tracker)

    def remove_provider(self, name: str) -> None:
        """Remove a provider at runtime."""
        self._providers.pop(name, None)
        self._router = Router(self._providers, self._tracker)

    # ------------------------------------------------------------------ #
    # Internal
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_dotenv(path: str) -> None:
        try:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, _, value = line.partition("=")
                        os.environ.setdefault(
                            key.strip(),
                            value.strip().strip('"').strip("'"),
                        )
        except FileNotFoundError:
            pass
