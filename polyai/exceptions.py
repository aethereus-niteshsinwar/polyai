class PolyAIError(Exception):
    pass


class NoCapacityError(PolyAIError):
    """
    All providers are exhausted or blocked for this request.
    Carries structured data so callers can react programmatically.

    Attributes:
        skip_reasons   — dict of {provider: reason_string}
        suggestions    — list of actionable strings
        token_count    — estimated input tokens for this request
    """
    def __init__(
        self,
        message: str,
        skip_reasons: dict | None = None,
        suggestions: list | None = None,
        token_count: int = 0,
    ):
        super().__init__(message)
        self.skip_reasons: dict[str, str] = skip_reasons or {}
        self.suggestions:  list[str]      = suggestions or []
        self.token_count:  int            = token_count


class ProviderError(PolyAIError):
    """A provider returned an unexpected unrecoverable error."""
    def __init__(self, provider: str, message: str):
        self.provider = provider
        super().__init__(f"[{provider}] {message}")


class NoProvidersConfigured(PolyAIError):
    """No API keys were provided or no provider files found."""
    pass
