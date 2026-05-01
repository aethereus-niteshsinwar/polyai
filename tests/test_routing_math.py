import tempfile
import time
import unittest
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from polyai.exceptions import NoCapacityError
from polyai.providers.base import BaseProvider, NormalizedResponse
from polyai.providers.config import ProviderLimits
from polyai.router import Router
from polyai.tracker import RateLimitTracker


class FakeProvider(BaseProvider):
    def __init__(
        self,
        name: str,
        limits: ProviderLimits,
        speed_tps: int = 100,
        tool_quality: int = 3,
        supports_tools: bool = True,
    ):
        self.name = name
        self._limits = limits
        self._speed_tps = speed_tps
        self._tool_quality = tool_quality
        self._supports_tools = supports_tools

    @property
    def limits(self) -> ProviderLimits:
        return self._limits

    @property
    def context_window(self) -> int:
        return self._limits.context_window

    @property
    def default_model(self) -> str:
        return f"{self.name}-model"

    @property
    def models(self) -> list[str]:
        return [self.default_model]

    @property
    def speed_tps(self) -> int:
        return self._speed_tps

    @property
    def tool_quality(self) -> int:
        return self._tool_quality

    @property
    def supports_tools(self) -> bool:
        return self._supports_tools

    def chat(
        self,
        messages: list[dict],
        model: Optional[str] = None,
        tools: Optional[list] = None,
        **kwargs: Any,
    ) -> NormalizedResponse:
        raise NotImplementedError


class RoutingMathTests(unittest.TestCase):
    def tracker(self) -> RateLimitTracker:
        tmp = tempfile.NamedTemporaryFile(delete=False)
        tmp.close()
        Path(tmp.name).unlink(missing_ok=True)
        return RateLimitTracker(state_file=Path(tmp.name))

    def test_short_reset_is_held_for_exact_wait_under_30s(self):
        tracker = self.tracker()
        provider = FakeProvider("fast_reset", ProviderLimits(rpm=1, context_window=1000))
        tracker._minute_window["fast_reset"] = deque([(time.time() - 50, 10)])

        decision = Router({"fast_reset": provider}, tracker).pick(token_count=10)

        self.assertEqual(decision.provider.name, "fast_reset")
        self.assertGreater(decision.wait_seconds, 0)
        self.assertLessEqual(decision.wait_seconds, Router.SHORT_WAIT_THRESHOLD)

    def test_capacity_opening_in_six_seconds_waits_six_seconds(self):
        tracker = self.tracker()
        provider = FakeProvider("opens_soon", ProviderLimits(rpm=1, context_window=1000))
        tracker._minute_window["opens_soon"] = deque([(time.time() - 54, 10)])

        decision = Router({"opens_soon": provider}, tracker).pick(token_count=10)

        self.assertEqual(decision.provider.name, "opens_soon")
        self.assertGreaterEqual(decision.wait_seconds, 5.0)
        self.assertLessEqual(decision.wait_seconds, 7.0)

    def test_reset_beyond_30s_raises_capacity_error_instead_of_sleeping(self):
        tracker = self.tracker()
        provider = FakeProvider("slow_reset", ProviderLimits(rpm=1, context_window=1000))
        tracker._minute_window["slow_reset"] = deque([(time.time(), 10)])

        with self.assertRaises(NoCapacityError) as raised:
            Router({"slow_reset": provider}, tracker).pick(token_count=10)

        self.assertIn("beyond max hold", raised.exception.skip_reasons["slow_reset"])

    def test_context_limit_is_hard_filter_before_rate_math(self):
        tracker = self.tracker()
        small = FakeProvider("small", ProviderLimits(context_window=100))
        large = FakeProvider("large", ProviderLimits(context_window=1000), speed_tps=200)

        decision = Router({"small": small, "large": large}, tracker).pick(token_count=500)

        self.assertEqual(decision.provider.name, "large")
        self.assertEqual(decision.wait_seconds, 0)

    def test_available_provider_is_used_instead_of_waiting_for_better_score(self):
        tracker = self.tracker()
        available = FakeProvider(
            "available",
            ProviderLimits(context_window=1000),
            speed_tps=10,
            tool_quality=1,
        )
        waiting = FakeProvider(
            "waiting",
            ProviderLimits(rpm=1, context_window=1000),
            speed_tps=5000,
            tool_quality=5,
        )
        tracker._minute_window["waiting"] = deque([(time.time() - 50, 10)])

        decision = Router({"available": available, "waiting": waiting}, tracker).pick(
            token_count=10,
            prefer="quality",
        )

        self.assertEqual(decision.provider.name, "available")
        self.assertEqual(decision.wait_seconds, 0)

    def test_daily_exhausted_provider_does_not_block_minute_wait_candidate(self):
        tracker = self.tracker()
        daily_done = FakeProvider("daily_done", ProviderLimits(rpd=1, context_window=1000))
        minute_wait = FakeProvider("minute_wait", ProviderLimits(rpm=1, context_window=1000))
        tracker._daily["daily_done"] = {
            "date": str(datetime.now(timezone.utc).date()),
            "tokens": 0,
            "requests": 1,
        }
        tracker._minute_window["minute_wait"] = deque([(time.time() - 50, 10)])

        decision = Router({"daily_done": daily_done, "minute_wait": minute_wait}, tracker).pick(
            token_count=10
        )

        self.assertEqual(decision.provider.name, "minute_wait")
        self.assertGreater(decision.wait_seconds, 0)
        self.assertLessEqual(decision.wait_seconds, Router.SHORT_WAIT_THRESHOLD)

    def test_tools_skip_non_tool_provider(self):
        tracker = self.tracker()
        no_tools = FakeProvider(
            "plain",
            ProviderLimits(context_window=1000),
            speed_tps=1000,
            supports_tools=False,
        )
        tools = FakeProvider("tools", ProviderLimits(context_window=1000), speed_tps=10)

        decision = Router({"plain": no_tools, "tools": tools}, tracker).pick(
            token_count=10,
            has_tools=True,
        )

        self.assertEqual(decision.provider.name, "tools")


if __name__ == "__main__":
    unittest.main()
