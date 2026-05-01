"""
OpenRouter -- openai/gpt-oss-120b:free
Quality: PASS (97.9% AIME 2025, GPT-4o class reasoning)
Context: 131K  |  Free: 20 RPM / 200 RPD isolated per model  |  Resets: daily UTC

Each :free model on OpenRouter has its own isolated quota pool.
This file = one slot of 200 RPD. Add more openrouter_*.py files
to stack additional 200 RPD slots from the same API key.
"""
from openai import OpenAI
from .base import OpenAICompatibleProvider
from .config import ProviderLimits


class OpenRouterProvider(OpenAICompatibleProvider):
    name          = "openrouter"
    env_var       = "OPENROUTER_API_KEY"
    base_url      = "https://openrouter.ai/api/v1"
    default_model = "openai/gpt-oss-120b:free"
    models        = ["openai/gpt-oss-120b:free"]
    speed_tps     = 60          # OpenRouter routing adds ~200ms; underlying model is fast
    tool_quality  = 5           # GPT-4o class -- 97.9% AIME 2025, verified tool calling
    supports_tools = True

    limits = ProviderLimits(
        rpm=20,
        rpd=200,
        context_window=131_072,
    )

    def __init__(self, api_key: str):
        self._client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            default_headers={"HTTP-Referer": "https://github.com/polyai", "X-Title": "PolyAI"},
        )
