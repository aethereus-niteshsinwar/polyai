from .base import OpenAICompatibleProvider
from .config import ProviderLimits


class MistralProvider(OpenAICompatibleProvider):
    name          = "mistral"
    base_url      = "https://api.mistral.ai/v1"
    default_model = "mistral-small-latest"
    models        = ["mistral-small-latest", "mistral-large-latest", "codestral-latest"]
    speed_tps     = 150
    tool_quality  = 3
    supports_tools = True

    limits = ProviderLimits(
        rpm=2,                      # very restrictive — used as overflow tank
        tpm_monthly=1_000_000_000,  # 1 billion tokens/month free
        context_window=131_072,
    )
