"""
OpenRouter -- nvidia/nemotron-3-super-120b-a12b:free
Quality: PASS (90.2% AIME 2025, NVIDIA's top reasoning model)
Context: 262K  |  Free: 20 RPM / 200 RPD isolated  |  Resets: daily UTC

Highest context window available on free OpenRouter tier (262K).
Preferred by router for long-context requests when Gemini quota is exhausted.
Same OPENROUTER_API_KEY as openrouter.py -- isolated daily quota per model.
"""
from .openrouter import OpenRouterProvider
from .config import ProviderLimits


class OpenRouterNemotronProvider(OpenRouterProvider):
    name          = "openrouter_nemotron"
    env_var       = "OPENROUTER_API_KEY"   # same key, isolated quota
    default_model = "nvidia/nemotron-3-super-120b-a12b:free"
    models        = ["nvidia/nemotron-3-super-120b-a12b:free"]
    speed_tps     = 40          # 120B MoE -- heavier than gpt-oss, adds latency
    tool_quality  = 4

    limits = ProviderLimits(
        rpm=20,
        rpd=200,
        context_window=262_144,  # 256K -- highest free context on OpenRouter
    )
