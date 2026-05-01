"""
ProviderLimits — extensible dataclass.

Each field is Optional so providers only declare what applies to them.
The tracker and router only enforce limits that are actually set.
Fields not relevant to a provider are left as None and silently ignored.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ProviderLimits:
    # ── Per-minute ──────────────────────────────────────────────────
    rpm: Optional[int] = None           # requests per minute
    tpm: Optional[int] = None           # tokens per minute

    # ── Per-hour ────────────────────────────────────────────────────
    rph: Optional[int] = None           # requests per hour
    tph: Optional[int] = None           # tokens per hour

    # ── Per-day ─────────────────────────────────────────────────────
    rpd: Optional[int] = None           # requests per day
    tpd: Optional[int] = None           # tokens per day

    # ── Per-month ────────────────────────────────────────────────────
    tpm_monthly: Optional[int] = None   # tokens per month (e.g. Mistral 1B/month)

    # ── Model capability ─────────────────────────────────────────────
    context_window: int = 8_192         # max tokens in a single request

    # ── Any provider-specific extras ─────────────────────────────────
    # e.g. {"image_rpm": 5, "audio_tpm": 1000}
    extras: dict = field(default_factory=dict)

    # Reset assumptions. Provider files can override these when a free tier
    # publishes a different reset schedule.
    daily_reset_hour_utc: int = 0
    monthly_reset_day: int = 1
    monthly_reset_hour_utc: int = 0
