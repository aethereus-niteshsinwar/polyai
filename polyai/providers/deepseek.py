from .base import OpenAICompatibleProvider
from .config import ProviderLimits


class DeepSeekProvider(OpenAICompatibleProvider):
    name          = "deepseek"
    base_url      = "https://api.deepseek.com/v1"
    default_model = "deepseek-chat"
    models        = ["deepseek-chat", "deepseek-reasoner"]
    speed_tps     = 200
    tool_quality  = 4
    supports_tools = True

    limits = ProviderLimits(
        rpm=60,
        tpm=60_000,
        context_window=131_072,
    )
