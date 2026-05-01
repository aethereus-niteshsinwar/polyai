"""
OpenRouter -- google/gemma-4-31b-it:free
Quality: PASS (89.2% AIME 2026 -- Google's latest Gemma, strongest 31B open model)
Context: 262K  |  Free: 20 RPM / 200 RPD isolated  |  Resets: daily UTC

Despite being 31B, Gemma 4 uses Google's latest training recipe and matches
much larger models on reasoning benchmarks. 262K context at 31B = fast + long.
Same OPENROUTER_API_KEY as openrouter.py -- isolated daily quota per model.
"""
from .openrouter import OpenRouterProvider
from .config import ProviderLimits


class OpenRouterGemma4Provider(OpenRouterProvider):
    name          = "openrouter_gemma4"
    env_var       = "OPENROUTER_API_KEY"
    default_model = "google/gemma-4-31b-it:free"
    models        = ["google/gemma-4-31b-it:free"]
    speed_tps     = 80          # 31B -- significantly faster than 120B models
    tool_quality  = 4

    limits = ProviderLimits(
        rpm=20,
        rpd=200,
        context_window=262_144,  # 256K -- matches Nemotron for highest free context
    )
