from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .exceptions import NoCapacityError
from .providers import PROVIDER_CLASSES
from .providers.base import BaseProvider
from .router import Router
from .tracker import RateLimitTracker


class SimulatedClock:
    def __init__(self, start: float = 0.0):
        self.current = start

    def __call__(self) -> float:
        return self.current

    def set(self, value: float) -> None:
        self.current = max(self.current, value)

    def advance(self, seconds: float) -> None:
        self.current += max(0.0, seconds)


@dataclass
class SimulationResult:
    attempted: int = 0
    served: int = 0
    immediate: int = 0
    held: int = 0
    failed: int = 0
    simulated_seconds: float = 0.0
    requested_rps: float = 0.0
    effective_rps: float = 0.0
    provider_counts: dict[str, int] = field(default_factory=dict)
    failure_reasons: dict[str, int] = field(default_factory=dict)
    wait_summary: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempted": self.attempted,
            "served": self.served,
            "immediate": self.immediate,
            "held": self.held,
            "failed": self.failed,
            "simulated_seconds": self.simulated_seconds,
            "requested_rps": self.requested_rps,
            "effective_rps": self.effective_rps,
            "provider_counts": self.provider_counts,
            "failure_reasons": self.failure_reasons,
            "wait_summary": self.wait_summary,
        }


def build_simulated_providers(names: Optional[Iterable[str]] = None) -> dict[str, BaseProvider]:
    selected = set(names) if names else set(PROVIDER_CLASSES)
    return {
        name: provider_cls(api_key="simulated-key")
        for name, provider_cls in PROVIDER_CLASSES.items()
        if name in selected
    }


def simulate_capacity(
    providers: dict[str, BaseProvider],
    token_count: int,
    requests_per_second: float,
    duration_seconds: float,
    has_tools: bool = False,
    prefer: str = "auto",
    max_hold_seconds: float = 30.0,
) -> SimulationResult:
    if token_count <= 0:
        raise ValueError("token_count must be > 0")
    if requests_per_second <= 0:
        raise ValueError("requests_per_second must be > 0")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be > 0")

    total_requests = max(1, int(math.floor(requests_per_second * duration_seconds)))
    interval = 1.0 / requests_per_second

    clock = SimulatedClock()
    provider_counts: Counter[str] = Counter()
    failure_reasons: Counter[str] = Counter()
    waits: list[float] = []

    tracker = RateLimitTracker(state_file=None, clock=clock, persist=False)
    router = Router(providers, tracker)
    router.SHORT_WAIT_THRESHOLD = max_hold_seconds

    for index in range(total_requests):
        clock.set(index * interval)

        try:
            decision = router.pick(
                token_count=token_count,
                has_tools=has_tools,
                prefer=prefer,
            )
        except NoCapacityError as exc:
            if exc.skip_reasons:
                for provider, reason in exc.skip_reasons.items():
                    failure_reasons[_failure_key(provider, reason)] += 1
            else:
                failure_reasons[str(exc)] += 1
            continue

        if decision.wait_seconds > max_hold_seconds:
            failure_reasons[
                f"{decision.provider.name}: reset beyond max hold {max_hold_seconds:.0f}s"
            ] += 1
            continue

        if decision.wait_seconds > 0:
            waits.append(decision.wait_seconds)
            clock.advance(decision.wait_seconds)

        tracker.record(decision.provider.name, token_count)
        provider_counts[decision.provider.name] += 1

    served = sum(provider_counts.values())
    attempted = total_requests
    simulated_seconds = max(duration_seconds, clock.current)
    wait_summary = _summarize_waits(waits)

    return SimulationResult(
        attempted=attempted,
        served=served,
        immediate=served - len(waits),
        held=len(waits),
        failed=attempted - served,
        simulated_seconds=round(simulated_seconds, 3),
        requested_rps=requests_per_second,
        effective_rps=round(served / simulated_seconds, 4) if simulated_seconds else 0.0,
        provider_counts=dict(provider_counts),
        failure_reasons=dict(failure_reasons),
        wait_summary=wait_summary,
    )


def sweep_capacity(
    providers: dict[str, BaseProvider],
    token_count: int,
    rates: Iterable[float],
    duration_seconds: float,
    has_tools: bool = False,
    prefer: str = "auto",
    max_hold_seconds: float = 30.0,
) -> list[SimulationResult]:
    return [
        simulate_capacity(
            providers=providers,
            token_count=token_count,
            requests_per_second=rate,
            duration_seconds=duration_seconds,
            has_tools=has_tools,
            prefer=prefer,
            max_hold_seconds=max_hold_seconds,
        )
        for rate in rates
    ]


def _summarize_waits(waits: list[float]) -> dict[str, float]:
    if not waits:
        return {"count": 0, "avg": 0.0, "p95": 0.0, "max": 0.0}

    sorted_waits = sorted(waits)
    p95_index = min(len(sorted_waits) - 1, math.ceil(len(sorted_waits) * 0.95) - 1)
    return {
        "count": len(waits),
        "avg": round(sum(waits) / len(waits), 3),
        "p95": round(sorted_waits[p95_index], 3),
        "max": round(max(waits), 3),
    }


def _failure_key(provider: str, reason: str) -> str:
    normalized = re.sub(
        r"; resets in .*?, beyond max hold \d+s",
        "; reset beyond max hold",
        reason,
    )
    return f"{provider}: {normalized}"
