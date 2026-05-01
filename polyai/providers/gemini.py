from .base import OpenAICompatibleProvider
from .config import ProviderLimits


class GeminiProvider(OpenAICompatibleProvider):
    name          = "gemini"
    base_url      = "https://generativelanguage.googleapis.com/v1beta/openai"
    default_model = "gemini-2.5-flash"
    models        = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-flash-lite"]
    speed_tps     = 238
    tool_quality  = 4
    supports_tools = True

    limits = ProviderLimits(
        rpm=10,
        tpm=250_000,
        rpd=250,               # hard daily request cap on free tier
        context_window=1_000_000,
    )
