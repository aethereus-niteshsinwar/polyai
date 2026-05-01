"""
PolyLLM — Advanced routing examples.
Shows prefer modes, tool calling, capacity check, and runtime provider management.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from polyai import PolyAI

ai = PolyAI.from_env()
print(f"Active providers: {ai.available_providers()}\n")

# 1. Prefer speed — routes to fastest provider (Cerebras 2450 TPS)
r = ai.chat(
    messages=[{"role": "user", "content": "Say 'hello' in 5 languages."}],
    prefer="speed",
    max_tokens=100,
)
print(f"[speed]   {r.provider} ({r.model}): {r.content[:80]}\n")

# 2. Prefer quality — routes to highest tool_quality provider
r = ai.chat(
    messages=[{"role": "user", "content": "Solve: if x^2 - 5x + 6 = 0, find x."}],
    prefer="quality",
    max_tokens=200,
)
print(f"[quality] {r.provider} ({r.model}): {r.content[:80]}\n")

# 3. Capacity preview — see routing decision without making an API call
msgs = [{"role": "user", "content": "What is the capital of France?"}]
cap = ai.capacity(messages=msgs)
print(f"[preview] Would route to: {cap['route']['provider']}")
print(f"          Wait: {cap['route']['wait_seconds']}s")
print(f"          Reason: {cap['route']['reason'][:100]}\n")

# 4. Status — remaining quota per provider
status = ai.status()
print("[status]  Remaining today:")
for name, s in status.items():
    rpd = s.get("remaining", {}).get("rpd", "∞")
    print(f"          {name:<22} {rpd} requests remaining")
