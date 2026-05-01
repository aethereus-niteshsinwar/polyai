from typing import Any


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """
    Estimate token count from messages without external dependencies.
    Uses the ~4 chars per token heuristic (accurate within 10-15%).
    Adds per-message overhead to match real tokenizer output.
    """
    total = 0
    for msg in messages:
        total += 4  # per-message overhead (role, separators)
        content = msg.get("content", "")
        if isinstance(content, str):
            total += max(len(content) // 4, 1)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    total += max(len(part.get("text", "")) // 4, 1)

        # Count tool call tokens if present
        for tc in msg.get("tool_calls", []):
            fn = tc.get("function", {})
            total += len(fn.get("name", "")) // 4
            total += len(fn.get("arguments", "")) // 4

    return max(total, 10)


def estimate_string_tokens(text: str) -> int:
    return max(len(text) // 4, 1)
