from .base import OpenAICompatibleProvider
from .config import ProviderLimits


class FireworksProvider(OpenAICompatibleProvider):
    name          = "fireworks"
    base_url      = "https://api.fireworks.ai/inference/v1"
    default_model = "accounts/fireworks/models/llama-v3p3-70b-instruct"
    models        = [
        "accounts/fireworks/models/llama-v3p3-70b-instruct",
        "accounts/fireworks/models/qwen3-235b-a22b",
    ]
    speed_tps     = 300
    tool_quality  = 3
    supports_tools = True

    limits = ProviderLimits(
        rpm=600,
        tpm=600_000,
        context_window=131_072,
    )
