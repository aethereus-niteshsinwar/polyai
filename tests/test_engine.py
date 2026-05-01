"""
PolyAI Engine — Live Test Suite
Tests routing, fallback, token tracking, and status reporting
across Groq, Cerebras, and Gemini.
"""

import sys
import time
import os

sys.path.insert(0, "C:/Users/NSinwar/Documents/polyai")
from polyai import PolyAI, NoCapacityError

GROQ_KEY     = os.environ.get("GROQ_API_KEY", "")
CEREBRAS_KEY = os.environ.get("CEREBRAS_API_KEY", "")
GEMINI_KEY   = os.environ.get("GEMINI_API_KEY", "")

missing = [
    name
    for name, key in {
        "GROQ_API_KEY": GROQ_KEY,
        "CEREBRAS_API_KEY": CEREBRAS_KEY,
        "GEMINI_API_KEY": GEMINI_KEY,
    }.items()
    if not key
]
if missing:
    raise SystemExit(
        "Missing live test API keys: "
        + ", ".join(missing)
        + ". Set them in the environment before running test_engine.py."
    )

PASS = "PASS"
FAIL = "FAIL"

results = []

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def check(label, condition, detail=""):
    status = PASS if condition else FAIL
    results.append((label, status))
    icon = "OK" if condition else "XX"
    print(f"  [{icon}] {label}")
    if detail:
        print(f"      {detail}")

# ─────────────────────────────────────────────────────────────
# INIT
# ─────────────────────────────────────────────────────────────
section("1. Initialisation")

ai = PolyAI(
    groq=GROQ_KEY,
    cerebras=CEREBRAS_KEY,
    gemini=GEMINI_KEY,
)

providers = ai.available_providers()
check("3 providers registered", set(providers) == {"groq", "cerebras", "gemini"},
      f"Got: {providers}")

check("Registry auto-discovered all files", len(providers) == 3)

# ─────────────────────────────────────────────────────────────
# TEST 1 — Basic chat, check NormalizedResponse shape
# ─────────────────────────────────────────────────────────────
section("2. Basic Chat — NormalizedResponse shape")

t0 = time.time()
r = ai.chat(messages=[{"role": "user", "content": "Reply with exactly: POLYAI_OK"}])
elapsed = time.time() - t0

check("Returns NormalizedResponse", hasattr(r, "content") and hasattr(r, "provider"))
check("provider field set",   r.provider in {"groq", "cerebras", "gemini"}, f"provider = {r.provider}")
check("model field set",      bool(r.model),   f"model = {r.model}")
check("input_tokens > 0",     r.input_tokens > 0,   f"input_tokens = {r.input_tokens}")
check("output_tokens > 0",    r.output_tokens > 0,  f"output_tokens = {r.output_tokens}")
check("total_tokens correct", r.total_tokens == r.input_tokens + r.output_tokens,
      f"{r.input_tokens} + {r.output_tokens} = {r.total_tokens}")
check("finish_reason set",    r.finish_reason in {"stop", "tool_calls", "length"},
      f"finish_reason = {r.finish_reason}")
check("raw response attached", r.raw is not None)
check("Response time < 5s",   elapsed < 5, f"{elapsed:.2f}s")
print(f"\n      Answered by: {r.provider} ({r.model})")
print(f"      Content    : {(r.content or '')[:80]}")

# ─────────────────────────────────────────────────────────────
# TEST 2 — Speed routing → should prefer Cerebras
# ─────────────────────────────────────────────────────────────
section("3. prefer='speed' — should route to Cerebras")

r_speed = ai.chat(
    messages=[{"role": "user", "content": "Say: FAST"}],
    prefer="speed",
)
check("prefer=speed routes to Cerebras", r_speed.provider == "cerebras",
      f"Routed to: {r_speed.provider}")

# ─────────────────────────────────────────────────────────────
# TEST 3 — Quality routing → should prefer Groq (tool_quality=5)
# ─────────────────────────────────────────────────────────────
section("4. prefer='quality' — should route to Groq")

r_quality = ai.chat(
    messages=[{"role": "user", "content": "Say: QUALITY"}],
    prefer="quality",
)
check("prefer=quality routes to Groq", r_quality.provider == "groq",
      f"Routed to: {r_quality.provider}")

# ─────────────────────────────────────────────────────────────
# TEST 4 — Tool calling → should prefer Groq (tool_quality=5)
# ─────────────────────────────────────────────────────────────
section("5. Tool Calling — routing + correct function call")

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_stock_price",
        "description": "Get the current stock price for a ticker symbol",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "e.g. AAPL"},
                "currency": {"type": "string", "enum": ["USD", "INR", "EUR"]},
            },
            "required": ["ticker"],
        },
    },
}]

r_tool = ai.chat(
    messages=[{"role": "user", "content": "What is the stock price of INFY in INR?"}],
    tools=TOOLS,
)
check("Tool request routes to Groq", r_tool.provider == "groq",
      f"Routed to: {r_tool.provider}")
check("finish_reason = tool_calls", r_tool.finish_reason == "tool_calls",
      f"finish_reason = {r_tool.finish_reason}")
check("tool_calls list not empty",  len(r_tool.tool_calls) > 0)

if r_tool.tool_calls:
    tc = r_tool.tool_calls[0]
    check("Correct tool name: get_stock_price", tc.name == "get_stock_price",
          f"Got: {tc.name}")
    check("Arguments is a string (raw JSON)", isinstance(tc.arguments, str),
          f"Arguments: {tc.arguments}")
    import json
    args = json.loads(tc.arguments)
    check("ticker extracted correctly", "ticker" in args, f"args = {args}")
    print(f"\n      Tool call: {tc.name}({tc.arguments})")

# ─────────────────────────────────────────────────────────────
# TEST 5 — Large context → skip Cerebras (8192 limit), route to Groq/Gemini
# ─────────────────────────────────────────────────────────────
section("6. Large Context Routing — Cerebras must be skipped (9K tokens)")

huge_msg = "The quick brown fox jumps over the lazy dog. " * 800  # ~9600 tokens

try:
    r_large = ai.chat(
        messages=[{"role": "user", "content": f"{huge_msg}\n\nRespond with: LARGE_OK"}],
        max_tokens=200,
    )
    # Success path — Groq or Gemini handled it
    check("Large ctx skips Cerebras (8K limit)", r_large.provider != "cerebras",
          f"Routed to: {r_large.provider}")
    check("Response received", bool(r_large.content or r_large.tool_calls))
    print(f"\n      Routed to: {r_large.provider} ({r_large.model})")
    print(f"      Input tokens: {r_large.input_tokens}")

except NoCapacityError as e:
    # Quota exhausted path — verify the error is informative and Cerebras was correctly excluded
    err_msg = str(e)
    check("Large ctx skips Cerebras (8K limit)",
          "cerebras" not in e.skip_reasons or "context" in e.skip_reasons.get("cerebras",""),
          "Cerebras correctly excluded for context size")
    check("NoCapacityError carries skip_reasons", bool(e.skip_reasons),
          f"skip_reasons: {e.skip_reasons}")
    check("NoCapacityError has actionable suggestions", "->" in err_msg,
          f"Error preview: {err_msg[:200]}")
    print(f"\n      (Quota exhausted — NoCapacityError correctly raised)")
    print(f"      Skipped: {list(e.skip_reasons.keys())}")

# ─────────────────────────────────────────────────────────────
# TEST 6 — Multi-turn conversation
# ─────────────────────────────────────────────────────────────
section("7. Multi-turn Conversation")

convo = [
    {"role": "user",      "content": "My name is Nitesh. Remember that."},
    {"role": "assistant", "content": "Got it! Your name is Nitesh."},
    {"role": "user",      "content": "What is my name?"},
]
r_multi = ai.chat(messages=convo)
check("Multi-turn response received",  bool(r_multi.content))
check("Name recalled in response",
      "nitesh" in (r_multi.content or "").lower(),
      f"Content: {(r_multi.content or '')[:100]}")

# ─────────────────────────────────────────────────────────────
# TEST 7 — Status / remaining capacity
# ─────────────────────────────────────────────────────────────
section("8. Status — Remaining Capacity Tracking")

status = ai.status()
check("Status returned for all 3 providers", set(status.keys()) == {"groq", "cerebras", "gemini"})

for pname, data in status.items():
    check(f"{pname}: has 'used' key",      "used"      in data)
    check(f"{pname}: has 'remaining' key", "remaining" in data)
    check(f"{pname}: has 'resets_in' key", "resets_in" in data)

    rem = data["remaining"]
    used = data["used"]
    resets = data["resets_in"]

    print(f"\n  -- {pname.upper()} --")
    print(f"     Used      : {used}")
    print(f"     Remaining : {rem}")
    print(f"     Resets in : {resets}")

# ─────────────────────────────────────────────────────────────
# TEST 8 — Runtime add/remove provider
# ─────────────────────────────────────────────────────────────
section("9. Runtime Add / Remove Provider")

# Add a duplicate under a fake name to test add_provider raises on unknown
try:
    ai.add_provider("unknown_llm", api_key="fake")
    check("Unknown provider raises ValueError", False)
except ValueError as e:
    check("Unknown provider raises ValueError", True, str(e))

# Remove Gemini, confirm it's gone
ai.remove_provider("gemini")
check("Gemini removed from pool", "gemini" not in ai.available_providers(),
      f"Remaining: {ai.available_providers()}")

# Add it back
ai.add_provider("gemini", api_key=GEMINI_KEY)
check("Gemini re-added successfully", "gemini" in ai.available_providers())

# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────
section("SUMMARY")
passed = sum(1 for _, s in results if s == PASS)
failed = sum(1 for _, s in results if s == FAIL)
total  = len(results)
print(f"\n  {passed}/{total} tests passed\n")
if failed:
    print("  Failed:")
    for name, status in results:
        if status == FAIL:
            print(f"    XX {name}")
else:
    print("  All tests passed!")
