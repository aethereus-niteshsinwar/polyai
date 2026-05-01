"""
SambaNova -- DeepSeek-V3.2
Quality: PASS (GPT-4o class, on par with best open-source reasoning)
Context: 163K  |  Free: 20 RPM / 20 RPD / 200K TPD isolated per model  |  Resets: daily UTC

SambaNova RDU hardware delivers fastest DeepSeek inference available.
Excluded from quality pool (reasoning below Gemini 2.5 Flash bar):
  - Llama-4-Maverick-17B-128E-Instruct  (61.2% MATH benchmark -- FAIL)
  - gemma-3-12b-it                       (12B too small -- FAIL)
"""
from .base import OpenAICompatibleProvider
from .config import ProviderLimits


class SambanovaProvider(OpenAICompatibleProvider):
    name          = "sambanova"
    env_var       = "SAMBANOVA_API_KEY"
    base_url      = "https://api.sambanova.ai/v1"
    default_model = "DeepSeek-V3.2"
    models        = ["DeepSeek-V3.2", "DeepSeek-V3.1"]
    speed_tps     = 200         # RDU hardware; DeepSeek-V3.2 ~200 TPS per user
    tool_quality  = 5           # DeepSeek-V3 matches GPT-4o on function calling
    supports_tools = True

    limits = ProviderLimits(
        rpm=20,
        rpd=20,                 # tight -- 20 req/day, use for quality long-context requests
        tpd=200_000,
        context_window=163_840, # DeepSeek-V3.2 163.8K context
    )
