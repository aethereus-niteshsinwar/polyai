"""
OpenRouter -- nousresearch/hermes-3-llama-3.1-405b:free
Quality: PASS (Llama 3.1 405B base: 87.3% MMLU -- one of the largest open models)
Context: 131K  |  Free: 20 RPM / 200 RPD isolated  |  Resets: daily UTC

405B parameters -- largest open model on the free tier.
Hermes 3 fine-tune from Nous Research improves instruction following and reasoning.
Highest parameter count = best reasoning depth at cost of throughput.
Same OPENROUTER_API_KEY as openrouter.py -- isolated daily quota per model.
"""
from .openrouter import OpenRouterProvider
from .config import ProviderLimits


class OpenRouter405BProvider(OpenRouterProvider):
    name          = "openrouter_405b"
    env_var       = "OPENROUTER_API_KEY"
    default_model = "nousresearch/hermes-3-llama-3.1-405b:free"
    models        = ["nousresearch/hermes-3-llama-3.1-405b:free"]
    speed_tps     = 25          # 405B dense model -- slowest but highest capacity
    tool_quality  = 4

    limits = ProviderLimits(
        rpm=20,
        rpd=200,
        context_window=131_072,
    )
