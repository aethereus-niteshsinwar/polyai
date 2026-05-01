from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from .exceptions import NoCapacityError
from .tracker import RateLimitTracker

if TYPE_CHECKING:
    from .providers.base import BaseProvider


@dataclass
class RoutingDecision:
    provider: "BaseProvider"
    wait_seconds: float          # 0 = serve now; >0 = hold this long first
    reason: str                  # human-readable explanation of the decision


class Router:
    """
    Picks the best provider for each request.

    Decision flow:
      1. Hard filter: context_window >= token_count  (too small → skip)
      2. Hard filter: supports_tools when tools requested
      3. Hard filter: wait > SHORT_WAIT_THRESHOLD or inf → long_wait / exhausted
      4. Continuous wait-adjusted score over all remaining candidates:
           score = capability(provider, prefer)
                 - wait_seconds * WAIT_PENALTY_PER_SECOND
                 - log2(context_window / token_count) * CONTEXT_WASTE_WEIGHT
         The context waste penalty routes small requests to the smallest
         sufficient window (preserves Gemini 1M quota for long documents).
         The wait penalty routes to a 0-wait provider even if it's slightly
         weaker than one needing a multi-second hold.
      5. Pick max score → RoutingDecision (sleep wait_seconds if > 0)
      6. If nothing survives → raise NoCapacityError with skip reasons
    """

    # Max seconds we'll suggest holding a request.
    # Providers needing longer waits are excluded before scoring.
    SHORT_WAIT_THRESHOLD = 30.0

    # Score penalty per second of wait.
    # Calibration: 5s wait = 10 pts, a 1-tier tool_quality gap = 15 pts.
    # A 0-wait provider wins unless the waiting one is meaningfully better.
    WAIT_PENALTY_PER_SECOND = 2.0

    # Score penalty for context over-provisioning.
    # Applied as log2(context_window / token_count) * weight.
    # A 1K-token request: Gemini 1M penalty ~20pts vs Groq 131K ~17pts → Groq preferred.
    # A 200K-token request: Nemotron 262K penalty ~0.8pts vs Gemini 1M ~4.6pts → Nemotron preferred.
    # Prevents burning scarce large-context daily quota on cheap short requests.
    CONTEXT_WASTE_WEIGHT = 2.0

    def __init__(self, providers: dict[str, "BaseProvider"], tracker: RateLimitTracker):
        self._providers = providers
        self._tracker   = tracker

    # ------------------------------------------------------------------ #
    # Public
    # ------------------------------------------------------------------ #

    def pick(
        self,
        token_count: int,
        has_tools: bool = False,
        prefer: str = "auto",
        exclude: Optional[set[str]] = None,
    ) -> RoutingDecision:
        exclude = exclude or set()

        # ── Steps 1-3: Hard filters ────────────────────────────────────
        candidates: list[tuple["BaseProvider", float, dict]] = []
        blocked_reasons: dict[str, str] = {}
        long_wait_pool: list[tuple["BaseProvider", float, dict]] = []
        exhausted_pool: list[tuple["BaseProvider", float, dict]] = []

        for name, provider in self._providers.items():
            if name in exclude:
                continue

            if provider.context_window < token_count:
                blocked_reasons[name] = (
                    f"context window too small "
                    f"({provider.context_window:,} < {token_count:,} estimated tokens)"
                )
                continue

            if has_tools and not provider.supports_tools:
                blocked_reasons[name] = (
                    "tools requested but provider does not support tool calling"
                )
                continue

            details = self._tracker.capacity_details(name, token_count, provider.limits)
            wait = details["wait_seconds"]

            if math.isinf(wait):
                blocked_reasons[name] = details["reason"]
                exhausted_pool.append((provider, wait, details))
            elif wait > self.SHORT_WAIT_THRESHOLD:
                blocked_reasons[name] = (
                    f"{details['reason']}; resets in {self._wait_label(wait)}, "
                    f"beyond max hold {self.SHORT_WAIT_THRESHOLD:.0f}s"
                )
                long_wait_pool.append((provider, wait, details))
            else:
                # wait == 0 or short wait (<= 30s): eligible
                candidates.append((provider, wait, details))

        # ── Steps 4-5: Continuous wait-adjusted scoring ────────────────
        if candidates:
            def adjusted_score(entry: tuple) -> float:
                p, wait, _ = entry
                return self._score(p, token_count, has_tools, prefer, wait)

            best = max(candidates, key=adjusted_score)
            p, wait, details = best

            if wait == 0:
                reason = (
                    f"Routed to {p.name} | score={adjusted_score(best):.1f} | "
                    f"wait=0s | context={p.context_window:,} | "
                    f"tool_quality={p.tool_quality} | speed={p.speed_tps}tps"
                )
            else:
                reason = (
                    f"Holding {wait:.1f}s for {p.name} | "
                    f"score={adjusted_score(best):.1f} after wait penalty | "
                    f"{details['reason']}"
                )

            return RoutingDecision(provider=p, wait_seconds=wait, reason=reason)

        # ── Step 6: Nothing eligible ───────────────────────────────────
        if long_wait_pool:
            soonest = min(long_wait_pool, key=lambda e: e[1])
            raise NoCapacityError(
                (
                    f"Best available reset is {self._wait_label(soonest[1])} away "
                    f"on {soonest[0].name}, which exceeds the max hold "
                    f"{self.SHORT_WAIT_THRESHOLD:.0f}s."
                ),
                skip_reasons=blocked_reasons,
                token_count=token_count,
            )

        if exhausted_pool:
            names = [p.name for p, _, _ in exhausted_pool]
            raise NoCapacityError(
                f"All providers daily/monthly exhausted: {names}. "
                "Quotas reset at their provider-specific reset times.",
                skip_reasons=blocked_reasons,
                token_count=token_count,
            )

        raise NoCapacityError(
            f"No providers can handle {token_count} tokens. "
            "All providers either have too small a context window, "
            "do not support the requested tools, or were excluded.",
            skip_reasons=blocked_reasons,
            token_count=token_count,
        )

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #

    def _score(
        self,
        provider: "BaseProvider",
        token_count: int,
        has_tools: bool,
        prefer: str,
        wait_seconds: float = 0.0,
    ) -> float:
        score = 0.0

        # ── Capability score (prefer mode) ──────────────────────────────
        if prefer == "speed":
            score += provider.speed_tps / 100.0

        elif prefer == "quality":
            score += provider.tool_quality * 10.0

        else:  # auto
            if has_tools:
                # Tool-calling requests: reasoning quality dominates
                score += provider.tool_quality * 15.0
                score += provider.speed_tps / 500.0
            else:
                # Non-tool requests: speed matters more, quality still counts
                score += provider.speed_tps / 200.0
                score += provider.tool_quality * 3.0

        # ── Headroom bonus: reward providers with quota to spare ────────
        pstatus   = self._tracker.status().get(provider.name, {})
        used_tpm  = pstatus.get("used", {}).get("tpm", 0)
        limit_tpm = provider.limits.tpm or 1
        score += (1.0 - used_tpm / limit_tpm) * 5.0

        # ── Low-RPM penalty: deprioritise near-unusable providers ───────
        if provider.limits.rpm is not None and provider.limits.rpm <= 2:
            score -= 20.0

        # ── Context waste penalty ───────────────────────────────────────
        # Prefer the smallest context window that fits the request.
        # Prevents routing 2K-token requests to Gemini 1M when Groq 131K works,
        # preserving Gemini's scarce 250 RPD/day for truly long documents.
        if token_count > 0:
            excess = provider.context_window / token_count
            score -= math.log2(excess) * self.CONTEXT_WASTE_WEIGHT

        # ── Wait penalty ────────────────────────────────────────────────
        # Each second of hold degrades score continuously.
        # A 0-wait provider beats a slightly-better provider needing a hold.
        # At WAIT_PENALTY_PER_SECOND=2.0: 7.5s hold costs 15pts = one tool_quality tier.
        score -= wait_seconds * self.WAIT_PENALTY_PER_SECOND

        return score

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _wait_label(seconds: float) -> str:
        if math.isinf(seconds):
            return "never"
        seconds = int(math.ceil(seconds))
        if seconds < 60:
            return f"{seconds}s"
        minutes, sec = divmod(seconds, 60)
        if minutes < 60:
            return f"{minutes}m {sec}s"
        hours, minutes = divmod(minutes, 60)
        if hours < 24:
            return f"{hours}h {minutes}m"
        days, hours = divmod(hours, 24)
        return f"{days}d {hours}h"
