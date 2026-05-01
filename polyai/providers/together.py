from .base import OpenAICompatibleProvider
from .config import ProviderLimits


class TogetherProvider(OpenAICompatibleProvider):
    name          = "together"
    base_url      = "https://api.together.xyz/v1"
    default_model = "meta-llama/Llama-3.3-70B-Instruct-Turbo"
    models        = [
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "Qwen/Qwen3-235B-A22B-Instruct-Turbo-FP8",
    ]
    speed_tps     = 300
    tool_quality  = 3
    supports_tools = True

    limits = ProviderLimits(
        rpm=60,
        tpm=60_000,
        context_window=131_072,
    )
