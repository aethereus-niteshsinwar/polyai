import unittest
from typing import Any, Optional

from polyai.providers.base import BaseProvider, NormalizedResponse
from polyai.providers.config import ProviderLimits
from polyai.simulator import simulate_capacity, sweep_capacity


class FakeProvider(BaseProvider):
    def __init__(self, name: str, limits: ProviderLimits, speed_tps: int = 100):
        self.name = name
        self._limits = limits
        self._speed_tps = speed_tps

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
        return 3

    @property
    def supports_tools(self) -> bool:
        return True

    def chat(
        self,
        messages: list[dict],
        model: Optional[str] = None,
        tools: Optional[list] = None,
        **kwargs: Any,
    ) -> NormalizedResponse:
        raise NotImplementedError


class CapacitySimulatorTests(unittest.TestCase):
    def test_simulator_routes_available_capacity_immediately(self):
        providers = {"p": FakeProvider("p", ProviderLimits(rpm=60, context_window=1000))}

        result = simulate_capacity(
            providers=providers,
            token_count=10,
            requests_per_second=1,
            duration_seconds=10,
        )

        self.assertEqual(result.attempted, 10)
        self.assertEqual(result.served, 10)
        self.assertEqual(result.immediate, 10)
        self.assertEqual(result.held, 0)

    def test_simulator_holds_until_soon_capacity_open(self):
        providers = {"p": FakeProvider("p", ProviderLimits(rpm=1, context_window=1000))}

        result = simulate_capacity(
            providers=providers,
            token_count=10,
            requests_per_second=1 / 55,
            duration_seconds=110,
        )

        self.assertEqual(result.attempted, 2)
        self.assertEqual(result.served, 2)
        self.assertEqual(result.immediate, 1)
        self.assertEqual(result.held, 1)
        self.assertGreaterEqual(result.wait_summary["max"], 5.0)
        self.assertLessEqual(result.wait_summary["max"], 6.0)

    def test_sweep_runs_multiple_rates(self):
        providers = {"p": FakeProvider("p", ProviderLimits(rpm=60, context_window=1000))}

        results = sweep_capacity(
            providers=providers,
            token_count=10,
            rates=[0.5, 1.0],
            duration_seconds=10,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual([r.requested_rps for r in results], [0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
