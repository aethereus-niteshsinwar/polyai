import os
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from typing import Any, Optional

from fastapi.testclient import TestClient

import polyai.client as client_module
import server
from polyai import PolyAI
from polyai.exceptions import NoCapacityError, NoProvidersConfigured, ProviderError
from polyai.providers import PROVIDER_CLASSES
from polyai.providers.base import BaseProvider, NormalizedResponse, ToolCall
from polyai.providers.config import ProviderLimits
from polyai.router import Router
from polyai.simulator import simulate_capacity
from polyai.tokenizer import estimate_string_tokens, estimate_tokens
from polyai.tracker import RateLimitTracker


class ScriptedProvider(BaseProvider):
    def __init__(
        self,
        name: str,
        limits: ProviderLimits,
        responses: Optional[list[Any]] = None,
        speed_tps: int = 100,
        tool_quality: int = 3,
        supports_tools: bool = True,
    ):
        self.name = name
        self._limits = limits
        self._responses = responses or []
        self._speed_tps = speed_tps
        self._tool_quality = tool_quality
        self._supports_tools = supports_tools
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {"messages": messages, "model": model, "tools": tools, "kwargs": kwargs}
        )
        if not self._responses:
            return response(self.name, "ok")
        next_response = self._responses.pop(0)
        if isinstance(next_response, Exception):
            raise next_response
        return next_response


class FakeClock:
    def __init__(self, now: float = 0.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeRateLimitError(Exception):
    pass


def response(provider: str, content: Optional[str], total_tokens: int = 20) -> NormalizedResponse:
    return NormalizedResponse(
        content=content,
        tool_calls=[],
        finish_reason="stop",
        provider=provider,
        model=f"{provider}-model",
        input_tokens=max(1, total_tokens // 2),
        output_tokens=max(1, total_tokens - total_tokens // 2),
        total_tokens=total_tokens,
        raw={"provider": provider},
    )


def tool_response(provider: str) -> NormalizedResponse:
    return NormalizedResponse(
        content=None,
        tool_calls=[ToolCall(id="call_1", name="lookup", arguments='{"id": 1}')],
        finish_reason="tool_calls",
        provider=provider,
        model=f"{provider}-model",
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        raw={},
    )


def make_ai(providers: dict[str, BaseProvider], clock: Optional[FakeClock] = None) -> PolyAI:
    ai = object.__new__(PolyAI)
    ai._providers = providers
    ai._tracker = RateLimitTracker(state_file=None, clock=clock, persist=False)
    ai._router = Router(providers, ai._tracker)
    return ai


class TokenizerAndModelsDiagnosisTests(unittest.TestCase):
    def test_tokenizer_counts_text_lists_and_tool_calls(self):
        messages = [
            {"role": "user", "content": "abcd" * 20},
            {"role": "user", "content": [{"type": "text", "text": "hello world"}]},
            {"role": "assistant", "tool_calls": [{"function": {"name": "lookup", "arguments": "{}"}}]},
        ]

        self.assertGreaterEqual(estimate_tokens(messages), 30)
        self.assertEqual(estimate_string_tokens("abcd"), 1)

    def test_normalized_response_to_dict_preserves_generic_shape(self):
        result = NormalizedResponse(
            content=None,
            tool_calls=[ToolCall(id="1", name="fn", arguments="{}")],
            finish_reason="tool_calls",
            provider="p",
            model="m",
            input_tokens=1,
            output_tokens=2,
            total_tokens=3,
            raw=object(),
        ).to_dict()

        self.assertNotIn("raw", result)
        self.assertEqual(result["tool_calls"][0]["name"], "fn")

    def test_provider_registry_discovers_expected_provider_files(self):
        expected = {
            "cerebras",
            "deepseek",
            "fireworks",
            "gemini",
            "groq",
            "mistral",
            "sambanova",
            "together",
        }

        self.assertTrue(expected.issubset(set(PROVIDER_CLASSES)))

    def test_exceptions_carry_actionable_structured_data(self):
        err = NoCapacityError("blocked", skip_reasons={"p": "quota"}, token_count=123)
        provider_err = ProviderError("p", "bad")

        self.assertEqual(err.skip_reasons["p"], "quota")
        self.assertEqual(err.token_count, 123)
        self.assertIn("[p]", str(provider_err))


class TrackerDiagnosisTests(unittest.TestCase):
    def test_tracker_records_status_and_resets_without_disk(self):
        clock = FakeClock(100)
        tracker = RateLimitTracker(state_file=None, clock=clock, persist=False)
        provider = ScriptedProvider("p", ProviderLimits(rpm=2, tpm=100, rpd=10))

        tracker.record("p", 20)
        status = tracker.status({"p": provider})

        self.assertEqual(status["p"]["used"]["rpm"], 1)
        self.assertEqual(status["p"]["remaining"]["tpm"], 80)
        self.assertIn("minute", status["p"]["reset_seconds"])

    def test_tracker_classifies_minute_hour_daily_monthly_and_request_limits(self):
        clock = FakeClock(100)
        tracker = RateLimitTracker(state_file=None, clock=clock, persist=False)

        minute = ProviderLimits(rpm=1, tpm=100, context_window=1000)
        tracker._minute_window["minute"] = deque([(clock.now - 55, 10)])
        minute_details = tracker.capacity_details("minute", 10, minute)
        self.assertEqual(minute_details["scope"], "minute")
        self.assertLessEqual(minute_details["wait_seconds"], 6)

        hour = ProviderLimits(rph=1, context_window=1000)
        tracker._hour_window["hour"] = deque([(clock.now - 3590, 10)])
        self.assertEqual(tracker.capacity_details("hour", 10, hour)["scope"], "hour")

        daily = ProviderLimits(rpd=1, context_window=1000)
        tracker.mark_exhausted_for_day("daily", daily)
        self.assertEqual(tracker.capacity_details("daily", 10, daily)["scope"], "daily")

        monthly = ProviderLimits(tpm_monthly=10, context_window=1000)
        tracker.mark_exhausted_for_month("monthly", monthly)
        self.assertEqual(tracker.capacity_details("monthly", 10, monthly)["scope"], "monthly")

        too_big = ProviderLimits(tpm=5, context_window=1000)
        self.assertEqual(tracker.capacity_details("too_big", 10, too_big)["scope"], "request")

    def test_tracker_state_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory(dir="c:\\tmp") as tmp:
            state_file = Path(tmp) / "state.json"
            tracker = RateLimitTracker(state_file=state_file)
            tracker.record("p", 11)
            tracker.record_failure("p", "test failure")

            loaded = RateLimitTracker(state_file=state_file)
            status = loaded.status({"p": ScriptedProvider("p", ProviderLimits(rpd=10))})

            self.assertEqual(status["p"]["used"]["rpd"], 1)


class RouterDiagnosisTests(unittest.TestCase):
    def test_router_immediate_wait_long_wait_exhausted_and_context_paths(self):
        clock = FakeClock(100)
        tracker = RateLimitTracker(state_file=None, clock=clock, persist=False)
        immediate = ScriptedProvider("immediate", ProviderLimits(context_window=1000), speed_tps=10)
        waiting = ScriptedProvider("waiting", ProviderLimits(rpm=1, context_window=1000), speed_tps=999)
        tracker._minute_window["waiting"] = deque([(clock.now - 55, 1)])

        decision = Router({"immediate": immediate, "waiting": waiting}, tracker).pick(10)
        self.assertEqual(decision.provider.name, "immediate")
        self.assertEqual(decision.wait_seconds, 0)

        hold = Router({"waiting": waiting}, tracker).pick(10)
        self.assertEqual(hold.provider.name, "waiting")
        self.assertGreater(hold.wait_seconds, 0)

        tracker._minute_window["waiting"] = deque([(clock.now, 1)])
        with self.assertRaises(NoCapacityError) as long_wait:
            Router({"waiting": waiting}, tracker).pick(10)
        self.assertIn("beyond max hold", str(long_wait.exception))

        small = ScriptedProvider("small", ProviderLimits(context_window=5))
        with self.assertRaises(NoCapacityError) as context:
            Router({"small": small}, tracker).pick(10)
        self.assertIn("context", context.exception.skip_reasons["small"])

    def test_router_skips_non_tool_provider_when_tools_requested(self):
        tracker = RateLimitTracker(state_file=None, persist=False)
        plain = ScriptedProvider("plain", ProviderLimits(context_window=1000), supports_tools=False, speed_tps=999)
        tools = ScriptedProvider("tools", ProviderLimits(context_window=1000), supports_tools=True, speed_tps=1)

        decision = Router({"plain": plain, "tools": tools}, tracker).pick(10, has_tools=True)

        self.assertEqual(decision.provider.name, "tools")


class ClientDiagnosisTests(unittest.TestCase):
    def test_chat_routes_success_records_tokens_and_capacity_reports(self):
        provider = ScriptedProvider("p", ProviderLimits(rpm=10, tpm=1000, context_window=10_000))
        ai = make_ai({"p": provider})

        result = ai.chat([{"role": "user", "content": "hello"}], max_tokens=10)
        capacity = ai.capacity(messages=[{"role": "user", "content": "hello"}], max_tokens=10)
        status = ai.status()

        self.assertEqual(result.provider, "p")
        self.assertEqual(status["p"]["used"]["rpd"], 1)
        self.assertTrue(capacity["route"]["can_route"])
        self.assertIn("capacity", capacity["providers"]["p"])

    def test_chat_falls_back_after_daily_rate_limit_error(self):
        original_rate_limit = client_module.RateLimitError
        client_module.RateLimitError = FakeRateLimitError
        try:
            failing = ScriptedProvider(
                "failing",
                ProviderLimits(rpd=10, context_window=10_000),
                responses=[FakeRateLimitError("daily quota exceeded")],
                speed_tps=999,
            )
            fallback = ScriptedProvider(
                "fallback",
                ProviderLimits(context_window=10_000),
                responses=[response("fallback", "ok")],
                speed_tps=1,
            )
            ai = make_ai({"failing": failing, "fallback": fallback})

            result = ai.chat([{"role": "user", "content": "hello"}], max_tokens=10)

            self.assertEqual(result.provider, "fallback")
            self.assertEqual(len(failing.calls), 1)
            self.assertEqual(len(fallback.calls), 1)
        finally:
            client_module.RateLimitError = original_rate_limit

    def test_chat_falls_back_after_empty_provider_response(self):
        empty = NormalizedResponse(
            content=None,
            tool_calls=[],
            finish_reason="stop",
            provider="empty",
            model="empty-model",
            input_tokens=1,
            output_tokens=0,
            total_tokens=1,
            raw={},
        )
        empty_provider = ScriptedProvider(
            "empty",
            ProviderLimits(rpd=10, context_window=10_000),
            responses=[empty],
            speed_tps=999,
        )
        fallback = ScriptedProvider(
            "fallback",
            ProviderLimits(context_window=10_000),
            responses=[response("fallback", "ok")],
            speed_tps=1,
        )
        ai = make_ai({"empty": empty_provider, "fallback": fallback})

        result = ai.chat([{"role": "user", "content": "hello"}], max_tokens=10)

        self.assertEqual(result.provider, "fallback")

    def test_chat_returns_tool_calls_without_text_content(self):
        provider = ScriptedProvider(
            "tooler",
            ProviderLimits(context_window=10_000),
            responses=[tool_response("tooler")],
        )
        ai = make_ai({"tooler": provider})

        result = ai.chat(
            [{"role": "user", "content": "lookup"}],
            tools=[{"type": "function", "function": {"name": "lookup", "parameters": {}}}],
            max_tokens=10,
        )

        self.assertEqual(result.finish_reason, "tool_calls")
        self.assertEqual(result.tool_calls[0].name, "lookup")

    def test_from_env_dynamic_registration_and_runtime_add_remove(self):
        previous = os.environ.get("GROQ_API_KEY")
        os.environ["GROQ_API_KEY"] = "test-key"
        try:
            ai = PolyAI.from_env()
            self.assertIn("groq", ai.available_providers())
            ai.remove_provider("groq")
            self.assertNotIn("groq", ai.available_providers())
            ai.add_provider("groq", "test-key")
            self.assertIn("groq", ai.available_providers())
        finally:
            if previous is None:
                os.environ.pop("GROQ_API_KEY", None)
            else:
                os.environ["GROQ_API_KEY"] = previous

    def test_constructor_rejects_missing_or_unknown_providers(self):
        with self.assertRaises(NoProvidersConfigured):
            PolyAI()
        with self.assertRaises(NoProvidersConfigured):
            PolyAI(unknown="key")


class ServerAndStressDiagnosisTests(unittest.TestCase):
    def test_fastapi_user_flow_chat_status_models_health(self):
        previous_client = server.ai_client
        server.ai_client = make_ai(
            {
                "api": ScriptedProvider(
                    "api",
                    ProviderLimits(context_window=10_000),
                    responses=[response("api", "served")],
                )
            }
        )
        try:
            app_client = TestClient(server.app)

            chat = app_client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 10},
            )
            status = app_client.get("/v1/status")
            models = app_client.get("/v1/models")
            health = app_client.get("/health")

            self.assertEqual(chat.status_code, 200)
            self.assertEqual(chat.json()["provider"], "api")
            self.assertEqual(status.status_code, 200)
            self.assertEqual(models.json()["data"][0]["id"], "auto")
            self.assertEqual(health.json()["status"], "ok")
        finally:
            server.ai_client = previous_client

    def test_fastapi_user_flow_returns_actionable_capacity_error(self):
        previous_client = server.ai_client
        server.ai_client = make_ai({"small": ScriptedProvider("small", ProviderLimits(context_window=5))})
        try:
            app_client = TestClient(server.app)
            chat = app_client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "x" * 1000}], "max_tokens": 10},
            )

            self.assertEqual(chat.status_code, 429)
            self.assertIn("Suggested actions", chat.json()["detail"])
        finally:
            server.ai_client = previous_client

    def test_stress_simulation_exercises_routing_under_pressure(self):
        providers = {
            "fast_small": ScriptedProvider("fast_small", ProviderLimits(rpm=3, tpm=300, context_window=1000), speed_tps=1000),
            "slow_large": ScriptedProvider("slow_large", ProviderLimits(rpm=10, tpm=1000, context_window=10_000), speed_tps=100),
        }

        result = simulate_capacity(
            providers=providers,
            token_count=100,
            requests_per_second=2,
            duration_seconds=10,
        )

        self.assertEqual(result.attempted, 20)
        self.assertGreater(result.served, 0)
        self.assertGreaterEqual(result.held + result.failed, 1)
        self.assertTrue(result.provider_counts)


if __name__ == "__main__":
    unittest.main()
