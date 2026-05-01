from .base import OpenAICompatibleProvider
from .config import ProviderLimits


class GroqProvider(OpenAICompatibleProvider):
    name         = "groq"
    base_url     = "https://api.groq.com/openai/v1"
    default_model = "qwen/qwen3-32b"
    models        = ["qwen/qwen3-32b", "llama-3.3-70b-versatile", "llama3-8b-8192"]
    speed_tps     = 390
    tool_quality  = 5          # best tested tool-calling accuracy
    supports_tools = True

    limits = ProviderLimits(
        rpm=60,
        tpm=6_000,
        rpd=14_400,
        context_window=131_072,
    )
