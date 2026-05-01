from .base import OpenAICompatibleProvider
from .config import ProviderLimits


class CerebrasProvider(OpenAICompatibleProvider):
    name          = "cerebras"
    base_url      = "https://api.cerebras.ai/v1"
    default_model = "llama3.1-8b"
    models        = ["llama3.1-8b", "qwen-3-235b-a22b-instruct-2507"]
    speed_tps     = 2450       # fastest available
    tool_quality  = 3
    supports_tools = True

    limits = ProviderLimits(
        rpm=30,
        tpm=60_000,
        rph=900,
        tph=1_000_000,
        rpd=14_400,
        tpd=1_000_000,         # 1M tokens/day free
        context_window=8_192,  # hard limit on free tier
    )
