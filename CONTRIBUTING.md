# Contributing to PolyLLM

Thanks for considering a contribution! PolyLLM is designed to be easy to extend.

## The easiest contribution: add a provider

1. Create `polyai/providers/yourprovider.py`
2. Extend `OpenAICompatibleProvider` with the right attributes
3. Run `python tests/test_comprehensive.py` — it auto-discovers your provider
4. Submit a PR

Use this template:

```python
"""
YourProvider -- model-name
Quality: PASS/FAIL (benchmark score -- why it meets/misses the bar)
Context: XK  |  Free: Y RPM / Z RPD  |  Resets: daily UTC
"""
from .base import OpenAICompatibleProvider
from .config import ProviderLimits

class YourProvider(OpenAICompatibleProvider):
    name          = "yourprovider"
    env_var       = "YOURPROVIDER_API_KEY"
    base_url      = "https://api.yourprovider.com/v1"
    default_model = "model-name"
    models        = ["model-name"]
    speed_tps     = 200          # measured or documented tokens/sec
    tool_quality  = 4            # 1–5: verified tool-calling accuracy
    supports_tools = True

    limits = ProviderLimits(
        rpm=60,
        rpd=1_000,
        context_window=131_072,
    )
```

## Quality bar

Every model in the default pool must meet the Gemini 2.5 Flash benchmark bar:
- MMLU ≥ 87% OR AIME ≥ 88% OR equivalent major benchmark
- Supports tool calling (function calling)
- Free tier available
- Context window ≥ 8K

Models below this bar can be added as opt-in providers with a clear warning in the docstring.

## Running tests

```bash
python tests/test_comprehensive.py
```

The test suite is provider-agnostic — it discovers all registered providers and runs 92 checks automatically. All must pass before a PR is merged.

## Areas to contribute

- **New providers**: Any free-tier LLM API that passes the quality bar
- **Router improvements**: Better scoring, new prefer modes, latency tracking
- **Dashboard**: Charts, history, export, dark/light toggle
- **Integrations**: LangChain, LlamaIndex, Haystack adapters
- **Async client**: `async def chat()` for high-throughput use cases
- **Streaming**: SSE streaming support in server.py
- **Docs**: Provider setup guides, examples, tutorials

## Code style

- No type annotation required, but add them where they help
- Keep provider files under 30 lines — they're just config, not logic
- No comments explaining WHAT code does — only WHY if non-obvious
- Run the test suite before submitting

## PR checklist

- [ ] `python tests/test_comprehensive.py` passes (all N/N)
- [ ] New provider has a docstring with quality benchmark source
- [ ] `.env.example` updated if a new env var is needed
- [ ] README provider table updated
