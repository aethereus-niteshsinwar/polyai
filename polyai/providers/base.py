"""
Base classes every provider must extend.

Two layers:
  BaseProvider          — pure ABC. Enforces the contract for ANY API shape.
  OpenAICompatibleProvider — implements BaseProvider for OpenAI-spec APIs.
                             Each provider file just sets class-level attributes.

To add a new OpenAI-compatible provider:
  1. Create providers/myprovider.py (see groq.py as template)
  2. Add its GROQ_API_KEY equivalent to .env
  Done — auto-discovered, no registration anywhere.

To add a completely different API (Anthropic, custom REST, etc.):
  1. Extend BaseProvider directly
  2. Implement all @abstractmethod methods
  3. Make chat() return NormalizedResponse
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from openai import OpenAI

from .config import ProviderLimits


# ------------------------------------------------------------------ #
# Standard response — identical shape regardless of provider
# ------------------------------------------------------------------ #

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str      # raw JSON string from the model


@dataclass
class NormalizedResponse:
    content: Optional[str]          # text reply (None when finish_reason="tool_calls")
    tool_calls: list[ToolCall]      # populated when model calls a function
    finish_reason: str              # "stop" | "tool_calls" | "length"
    provider: str
    model: str
    input_tokens: int               # from actual API response
    output_tokens: int
    total_tokens: int
    raw: Any = field(repr=False)    # original SDK object, always accessible

    def to_dict(self, include_raw: bool = False) -> dict[str, Any]:
        data = {
            "content": self.content,
            "tool_calls": [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                for tc in self.tool_calls
            ],
            "finish_reason": self.finish_reason,
            "provider": self.provider,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }
        if include_raw:
            data["raw"] = self.raw
        return data


# ------------------------------------------------------------------ #
# Contract — every provider MUST satisfy this
# ------------------------------------------------------------------ #

class BaseProvider(ABC):
    """
    Abstract base. Subclasses must:
      - Set `name` as a class-level string
      - Implement all @abstractmethod / @property below
      - Return NormalizedResponse from chat()
    """

    name: str
    env_var: str | None = None

    @property
    @abstractmethod
    def limits(self) -> ProviderLimits: ...

    @property
    @abstractmethod
    def context_window(self) -> int: ...

    @property
    @abstractmethod
    def default_model(self) -> str: ...

    @property
    @abstractmethod
    def models(self) -> list[str]: ...

    @property
    @abstractmethod
    def speed_tps(self) -> int: ...

    @property
    @abstractmethod
    def tool_quality(self) -> int: ...

    @property
    @abstractmethod
    def supports_tools(self) -> bool: ...

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        model: Optional[str] = None,
        tools: Optional[list] = None,
        **kwargs: Any,
    ) -> NormalizedResponse: ...


# ------------------------------------------------------------------ #
# Pre-built: any OpenAI-compatible provider
# ------------------------------------------------------------------ #

class OpenAICompatibleProvider(BaseProvider):
    """
    Full implementation for providers whose API follows the OpenAI spec.
    Provider files only declare class-level attributes — no __init__ needed.

    Required class attributes:
        name           : str
        base_url       : str
        default_model  : str
        models         : list[str]
        limits         : ProviderLimits
        speed_tps      : int
        tool_quality   : int   (1–5)
        supports_tools : bool
    """

    # Declared in each subclass — listed here for IDE discoverability
    base_url: str
    env_var: str | None = None
    default_model: str
    models: list[str]
    limits: ProviderLimits
    speed_tps: int
    tool_quality: int
    supports_tools: bool

    def __init__(self, api_key: str):
        self._client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
        )

    # ── Satisfy abstract properties via class-level attributes ────── #

    @property
    def context_window(self) -> int:
        return self.limits.context_window

    # (limits, default_model, models, speed_tps, tool_quality, supports_tools
    #  are class attributes — Python resolves them through the MRO so the
    #  @abstractmethod requirement is satisfied automatically.)

    # ── Core chat ─────────────────────────────────────────────────── #

    def chat(
        self,
        messages: list[dict],
        model: Optional[str] = None,
        tools: Optional[list] = None,
        **kwargs: Any,
    ) -> NormalizedResponse:
        params: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": messages,
            **kwargs,
        }
        if tools:
            params["tools"] = tools
            params.setdefault("tool_choice", "auto")

        raw = self._client.chat.completions.create(**params)
        return self._normalize(raw, params["model"])

    def _normalize(self, raw: Any, model: str) -> NormalizedResponse:
        """
        Convert OpenAI ChatCompletion → NormalizedResponse.
        Override this if your provider returns a slightly different structure.
        """
        choice = raw.choices[0]
        msg    = choice.message
        usage  = raw.usage

        tool_calls = [
            ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments)
            for tc in (msg.tool_calls or [])
        ]

        return NormalizedResponse(
            content=msg.content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason or "stop",
            provider=self.name,
            model=model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
            raw=raw,
        )
