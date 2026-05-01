# PolyLLM

**One API. All your free LLM providers. Zero cost.**

PolyLLM is an open-source intelligent router that unifies Groq, Cerebras, Gemini, SambaNova, and OpenRouter under a single OpenAI-compatible API. It automatically routes each request to the best available provider — matching context size, respecting rate limits, and falling back silently when a provider is busy.

```python
from polyai import PolyAI

ai = PolyAI.from_env()
response = ai.chat(messages=[{"role": "user", "content": "Hello!"}])
print(response.content)
# → Answered by Cerebras (2450 TPS), Groq, Gemini, or whichever had capacity
```

---

## Why PolyLLM?

Every major LLM provider offers a free tier. The problem: each one has its own rate limits, context windows, SDKs, and failure modes. When you hit the cap on one, your app breaks.

PolyLLM solves this by treating all your free API keys as one unified pool:

- **29,870 free requests/day** across 8 providers from 5 API keys
- **Zero infrastructure** — just a Python package and your existing keys
- **Drop-in OpenAI replacement** — same SDK, same message format
- **Smart routing** — context-aware, wait-adjusted, quality-optimized
- **Live dashboard** — see routing decisions in real time

---

## Providers

| Provider | Model | Context | Speed | Quality | Free Limit |
|---|---|---|---|---|---|
| Cerebras | llama3.1-8b | 8K | 2,450 tps | ★★★ | 14,400 RPD |
| Groq | qwen3-32b | 131K | 390 tps | ★★★★★ | 14,400 RPD |
| Gemini | gemini-2.5-flash | 1M | 238 tps | ★★★★ | 250 RPD |
| SambaNova | DeepSeek-V3.2 | 163K | 200 tps | ★★★★★ | 20 RPD |
| OpenRouter | gpt-oss-120b | 131K | 60 tps | ★★★★★ | 200 RPD |
| OpenRouter | nemotron-120b | 262K | 40 tps | ★★★★ | 200 RPD |
| OpenRouter | gemma4-31b | 262K | 80 tps | ★★★★ | 200 RPD |
| OpenRouter | hermes3-405b | 131K | 25 tps | ★★★★ | 200 RPD |

**Combined free capacity: 200 RPM · 316K TPM · 29,870 RPD**

One OpenRouter API key unlocks 4 isolated model slots — each with its own independent 200 RPD quota.

---

## Installation

```bash
pip install openai          # the only dependency
git clone https://github.com/yourusername/polyllm
cd polyllm
cp .env.example .env        # fill in your keys
```

### Get your free API keys

| Provider | Sign up | Free tier |
|---|---|---|
| Groq | https://console.groq.com | 14,400 RPD |
| Cerebras | https://cloud.cerebras.ai | 14,400 RPD |
| Gemini | https://aistudio.google.com | 250 RPD |
| SambaNova | https://cloud.sambanova.ai | 20 RPD |
| OpenRouter | https://openrouter.ai | 200 RPD/model |

---

## Quick Start

### Python SDK

```python
from polyai import PolyAI

ai = PolyAI.from_env()   # reads .env automatically

# Basic chat
response = ai.chat(messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "Explain quantum entanglement simply."}
])
print(response.content)
print(f"Answered by: {response.provider} ({response.model})")

# Prefer speed for simple tasks
fast = ai.chat(messages=[...], prefer="speed")

# Prefer quality for complex reasoning
smart = ai.chat(messages=[...], prefer="quality")

# Tool calling — automatically routes to a tool-capable provider
tools = [{"type": "function", "function": {"name": "get_weather", ...}}]
result = ai.chat(messages=[...], tools=tools)
```

### OpenAI-compatible REST server (any language)

```bash
python server.py
# PolyLLM Gateway started
# Providers (8): cerebras, gemini, groq, openrouter, ...
# Dashboard: http://localhost:8000
```

```python
# Python — identical to openai SDK
import openai
client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="any")
res = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

```javascript
// JavaScript/TypeScript
import OpenAI from "openai";
const ai = new OpenAI({ baseURL: "http://localhost:8000/v1", apiKey: "any" });
const res = await ai.chat.completions.create({
    model: "auto",
    messages: [{ role: "user", content: "Hello!" }]
});
```

```bash
# curl
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello!"}]}'
```

### Live Dashboard

Open `http://localhost:8000` after starting the server:

- **Provider health panel** — RPD remaining, model names, quality scores
- **Chat interface** — test any prompt directly
- **Routing log** — see which provider answered and why, in real time
- **Capacity meters** — combined RPM, RPD, tokens remaining

---

## Routing Algorithm

Every request goes through a 4-step decision:

```
1. Context filter    context_window >= token_count        (hard: too small → skip)
2. Tools filter      supports_tools when tools= passed    (hard: can't call → skip)
3. Wait filter       wait > 30s or inf → excluded         (hard: too long → skip)
4. Score ranking     pick highest wait-adjusted score:

   score = capability(provider, prefer)
         - wait_seconds × 2.0          ← wait penalty  (0s wait beats 5% better spec)
         - log2(ctx/tokens) × 2.0      ← context waste (don't burn Gemini 1M on 1K msgs)
```

**Context tier routing (the key insight):**  
A 500-token request routes to Groq 131K, not Gemini 1M. This preserves Gemini's precious 250 RPD/day for requests that actually need 1M context. Small requests never consume large-context quota.

**Wait-adjusted scoring:**  
A provider needing a 15-second window reset loses 30 score points. A 1-tier quality gap is only 15 points. So a quality=4 provider available now beats a quality=5 provider needing a 15s hold.

---

## Project Structure

```
polyllm/
├── polyai/                     # Python package (pip-installable)
│   ├── client.py               # PolyAI — main entry point
│   ├── router.py               # Routing algorithm + scoring
│   ├── tracker.py              # Rate limit tracking (sliding windows)
│   ├── tokenizer.py            # Token estimation
│   ├── simulator.py            # Capacity simulation tools
│   ├── exceptions.py           # Error types
│   └── providers/              # One file per provider — drop in to add
│       ├── groq.py
│       ├── cerebras.py
│       ├── gemini.py
│       ├── sambanova.py
│       ├── openrouter.py       # Base class (adds required headers)
│       ├── openrouter_nemotron.py
│       ├── openrouter_gemma4.py
│       ├── openrouter_405b.py
│       ├── mistral.py          # Optional paid-tier providers
│       ├── deepseek.py
│       ├── together.py
│       └── fireworks.py
├── dashboard/
│   └── index.html              # Live routing dashboard (served at GET /)
├── tests/
│   └── test_comprehensive.py   # 92-test suite (unit + integration + stress)
├── examples/
│   ├── basic_chat.py
│   └── advanced_routing.py
├── server.py                   # FastAPI gateway (OpenAI-compatible)
├── .env.example                # Copy to .env and fill keys
└── pyproject.toml
```

### Adding a new provider

Drop a file in `polyai/providers/`. That's it — auto-discovered at startup.

```python
# polyai/providers/myprovider.py
from .base import OpenAICompatibleProvider
from .config import ProviderLimits

class MyProvider(OpenAICompatibleProvider):
    name          = "myprovider"
    env_var       = "MYPROVIDER_API_KEY"
    base_url      = "https://api.myprovider.com/v1"
    default_model = "my-model-7b"
    models        = ["my-model-7b"]
    speed_tps     = 200
    tool_quality  = 4
    supports_tools = True
    limits = ProviderLimits(rpm=60, rpd=1000, context_window=131_072)
```

No registration, no import changes, no config updates. The registry discovers it on next import.

---

## Status & Capacity

```python
ai.status()           # per-provider usage, remaining limits, reset times
ai.capacity(messages) # routing preview without making an API call

# Example output:
# {
#   "route": {"can_route": True, "provider": "cerebras", "wait_seconds": 0},
#   "aggregate_remaining": {"rpm": 197, "rpd": 29820, "tpd": 1199000}
# }
```

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Adding a provider, improving the router scoring, or building integrations are all great places to start.

---

## License

MIT — free to use in personal and commercial projects.
