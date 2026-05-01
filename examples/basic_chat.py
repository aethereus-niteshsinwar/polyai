"""
PolyAI — Usage Examples
"""
from polyai import PolyAI

# ── 1. Init — only pass keys you have, rest auto-skipped ──────────────────
ai = PolyAI(
    groq="gsk_...",
    cerebras="csk_...",
    gemini="AIza...",
    # sambanova="sn_...",    # just add the key — file already exists
    # deepseek="sk_...",
)

# Or load everything from .env automatically
# ai = PolyAI.from_env()

print("Active providers:", ai.available_providers())

# ── 2. Basic chat — router picks best provider automatically ───────────────
response = ai.chat(
    messages=[{"role": "user", "content": "What is quantum entanglement?"}]
)

# NormalizedResponse — same fields regardless of which provider answered
print(f"Provider used : {response.provider}")
print(f"Model used    : {response.model}")
print(f"Tokens in/out : {response.input_tokens} / {response.output_tokens}")
print(f"Answer        : {response.content}")

# ── 3. Speed-first — routes to Cerebras (2450 tok/s) ─────────────────────
response = ai.chat(
    messages=[{"role": "user", "content": "Summarise in one line: " + "word " * 500}],
    prefer="speed",
)
print(f"\nSpeed route → {response.provider}: {response.content}")

# ── 4. Tool calling — routes to Groq (highest tool_quality=5) ────────────
response = ai.chat(
    messages=[{"role": "user", "content": "Get the weather in Hyderabad."}],
    tools=[{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }],
)
if response.tool_calls:
    tc = response.tool_calls[0]
    print(f"\nTool call → {tc.name}({tc.arguments})  via {response.provider}")

# ── 5. Large context — auto-routes to Gemini (skips Cerebras 8K limit) ────
big_doc = "word " * 20_000  # ~20K tokens
response = ai.chat(
    messages=[{"role": "user", "content": f"{big_doc}\n\nSummarise in 3 bullet points."}]
)
print(f"\nLarge context → {response.provider} (context: {response.model})")

# ── 6. Check remaining capacity per provider ──────────────────────────────
print("\n── Usage Status ──")
for provider, data in ai.status().items():
    print(
        f"{provider:12} | "
        f"used: {data['used']} | "
        f"remaining: {data['remaining']} | "
        f"resets: {data['resets_in']}"
    )

# ── 7. Add a new provider at runtime (no restart needed) ──────────────────
ai.add_provider("sambanova", api_key="sn_...")
print("\nProviders now:", ai.available_providers())

# ── 8. Remove a provider at runtime ───────────────────────────────────────
ai.remove_provider("mistral")
