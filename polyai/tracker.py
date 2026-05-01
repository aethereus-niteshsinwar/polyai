"""
RateLimitTracker

Tracks per-provider usage with sliding windows + disk persistence.
Reports remaining capacity for every limit the provider declared.
"""

import json
import math
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Optional

from .providers.config import ProviderLimits


class RateLimitTracker:

    STATE_FILE = Path.home() / ".polyai" / "state.json"

    def __init__(
        self,
        state_file: Optional[Path] = None,
        clock: Optional[Callable[[], float]] = None,
        persist: bool = True,
    ):
        self._persist = persist
        self._state_file = state_file or self.STATE_FILE if persist else state_file
        if self._persist and self._state_file is not None:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._clock = clock or time.time

        # provider -> deque[(timestamp, tokens)]
        self._minute_window: dict[str, deque] = {}
        self._hour_window:   dict[str, deque] = {}

        self._daily, self._monthly, self._failures = self._load()

    def _now(self) -> float:
        return self._clock()

    # ------------------------------------------------------------------ #
    # Capacity check — called by router before every request
    # ------------------------------------------------------------------ #

    def has_capacity(self, provider: str, token_count: int, limits: ProviderLimits) -> bool:
        with self._lock:
            self._clean(provider)
            min_w  = self._minute_window.get(provider, deque())
            hour_w = self._hour_window.get(provider, deque())

            req_in_min  = len(min_w)
            tok_in_min  = sum(t for _, t in min_w)
            req_in_hour = len(hour_w)
            tok_in_hour = sum(t for _, t in hour_w)

            daily   = self._today_record(provider)
            monthly = self._month_record(provider)

            checks = [
                (limits.rpm,         req_in_min  + 1,           "RPM"),
                (limits.tpm,         tok_in_min  + token_count,  "TPM"),
                (limits.rph,         req_in_hour + 1,            "RPH"),
                (limits.tph,         tok_in_hour + token_count,  "TPH"),
                (limits.rpd,         daily["requests"] + 1,      "RPD"),
                (limits.tpd,         daily["tokens"] + token_count, "TPD"),
                (limits.tpm_monthly, monthly["tokens"] + token_count, "Monthly-TPM"),
            ]
            for limit, used, _ in checks:
                if limit is not None and used > limit:
                    return False

            return True

    # ------------------------------------------------------------------ #
    # Record — called after every successful request
    # ------------------------------------------------------------------ #

    def record(self, provider: str, tokens: int) -> None:
        with self._lock:
            now = self._now()
            for window_dict in (self._minute_window, self._hour_window):
                if provider not in window_dict:
                    window_dict[provider] = deque()
                window_dict[provider].append((now, tokens))

            daily = self._today_record(provider)
            daily["tokens"]   += tokens
            daily["requests"] += 1

            monthly = self._month_record(provider)
            monthly["tokens"]   += tokens
            monthly["requests"] += 1

            self._save()

    def seconds_until_capacity(
        self, provider: str, token_count: int, limits: ProviderLimits
    ) -> float:
        """
        Returns how many seconds until this provider can serve token_count tokens.

          0           → available right now
          0 < N < inf → sliding window clears in N seconds (worth waiting)
          inf         → daily or monthly quota gone (resets in hours/days, not worth waiting)
        """
        with self._lock:
            self._clean(provider)
            now = self._now()

            daily   = self._today_record(provider)
            monthly = self._month_record(provider)

            # ── Daily / monthly exhaustion → inf (resets in hours/days, not worth waiting) ──
            # Router uses math.isinf() to detect exhausted providers and route elsewhere
            # or raise NoCapacityError. Actual reset times are exposed via status().
            if limits.rpd is not None and daily["requests"] >= limits.rpd:
                return float("inf")
            if limits.tpd is not None and daily["tokens"] + token_count > limits.tpd:
                if token_count > limits.tpd:
                    return float("inf")
                return float("inf")
            if limits.tpm_monthly is not None and monthly["tokens"] + token_count > limits.tpm_monthly:
                return float("inf")

            min_w  = self._minute_window.get(provider, deque())
            hour_w = self._hour_window.get(provider, deque())
            wait   = 0.0

            # ── RPM: how long until oldest request falls out of 60s window ─
            if limits.rpm is not None and len(min_w) >= limits.rpm:
                oldest_ts = min_w[0][0]
                wait = max(wait, 60.0 - (now - oldest_ts) + 0.1)

            # ── TPM: find the oldest token batch that frees enough room ────
            if limits.tpm is not None:
                tokens_in_window = sum(t for _, t in min_w)
                if tokens_in_window + token_count > limits.tpm:
                    cumulative = 0
                    for ts, tok in min_w:
                        cumulative += tok
                        if tokens_in_window - cumulative + token_count <= limits.tpm:
                            wait = max(wait, 60.0 - (now - ts) + 0.1)
                            break
                    else:
                        # Even removing everything still not enough → inf
                        return float("inf")

            # ── RPH / TPH ───────────────────────────────────────────────────
            if limits.rph is not None and len(hour_w) >= limits.rph:
                oldest_ts = hour_w[0][0]
                wait = max(wait, 3600.0 - (now - oldest_ts) + 0.1)

            if limits.tph is not None:
                tokens_in_hour = sum(t for _, t in hour_w)
                if tokens_in_hour + token_count > limits.tph:
                    if token_count > limits.tph:
                        return float("inf")
                    oldest_ts = hour_w[0][0] if hour_w else now
                    wait = max(wait, 3600.0 - (now - oldest_ts) + 0.1)

            return max(wait, 0.0)

    def capacity_details(
        self, provider: str, token_count: int, limits: ProviderLimits
    ) -> dict:
        """
        Structured capacity math for routing decisions.

        scope is one of: now, minute, hour, daily, monthly, request.
        """
        wait = self.seconds_until_capacity(provider, token_count, limits)

        if wait == 0:
            return self._capacity_result(True, 0.0, "now", None, "capacity available now")

        if limits.context_window < token_count:
            return self._capacity_result(
                False,
                float("inf"),
                "request",
                "context_window",
                "request is larger than provider context window",
            )

        if limits.tpm is not None and token_count > limits.tpm:
            return self._capacity_result(
                False,
                float("inf"),
                "request",
                "tpm",
                "request is larger than provider tokens-per-minute cap",
            )
        if limits.tph is not None and token_count > limits.tph:
            return self._capacity_result(
                False,
                float("inf"),
                "request",
                "tph",
                "request is larger than provider tokens-per-hour cap",
            )
        if limits.tpd is not None and token_count > limits.tpd:
            return self._capacity_result(
                False,
                float("inf"),
                "request",
                "tpd",
                "request is larger than provider daily token cap",
            )
        if limits.tpm_monthly is not None and token_count > limits.tpm_monthly:
            return self._capacity_result(
                False,
                float("inf"),
                "request",
                "tpm_monthly",
                "request is larger than provider monthly token cap",
            )

        with self._lock:
            self._clean(provider)
            daily = self._today_record(provider)
            monthly = self._month_record(provider)
            min_w = self._minute_window.get(provider, deque())
            hour_w = self._hour_window.get(provider, deque())

            if limits.rpd is not None and daily["requests"] >= limits.rpd:
                return self._capacity_result(False, wait, "daily", "rpd", "daily request quota exhausted")
            if limits.tpd is not None and daily["tokens"] + token_count > limits.tpd:
                return self._capacity_result(False, wait, "daily", "tpd", "daily token quota exhausted")
            if limits.tpm_monthly is not None and monthly["tokens"] + token_count > limits.tpm_monthly:
                return self._capacity_result(False, wait, "monthly", "tpm_monthly", "monthly token quota exhausted")
            if limits.rph is not None and len(hour_w) >= limits.rph:
                return self._capacity_result(False, wait, "hour", "rph", "requests-per-hour quota waiting for reset")
            if limits.tph is not None and sum(t for _, t in hour_w) + token_count > limits.tph:
                return self._capacity_result(False, wait, "hour", "tph", "tokens-per-hour quota waiting for reset")
            if limits.rpm is not None and len(min_w) >= limits.rpm:
                return self._capacity_result(False, wait, "minute", "rpm", "requests-per-minute quota waiting for reset")
            if limits.tpm is not None and sum(t for _, t in min_w) + token_count > limits.tpm:
                return self._capacity_result(False, wait, "minute", "tpm", "tokens-per-minute quota waiting for reset")

        return self._capacity_result(False, wait, "request", None, "capacity unavailable")

    def mark_limited(self, provider: str) -> None:
        """Block a provider for 60s after a per-minute 429."""
        with self._lock:
            now = self._now()
            if provider not in self._minute_window:
                self._minute_window[provider] = deque()
            for _ in range(500):
                self._minute_window[provider].append((now, 9_999_999))

    def mark_exhausted_for_day(self, provider: str, limits: ProviderLimits) -> None:
        """
        Pin daily counters to their ceiling so has_capacity() returns False
        for the rest of the day without waiting for a window clean.
        Called when a 429 confirms a daily/monthly quota is blown.
        """
        with self._lock:
            daily = self._today_record(provider)
            if limits.rpd is not None:
                daily["requests"] = limits.rpd
            if limits.tpd is not None:
                daily["tokens"] = limits.tpd
            self._save()

    def mark_exhausted_for_month(self, provider: str, limits: ProviderLimits) -> None:
        """Pin monthly token counter to ceiling for the rest of the month."""
        with self._lock:
            monthly = self._month_record(provider)
            if limits.tpm_monthly is not None:
                monthly["tokens"] = limits.tpm_monthly
            self._save()

    def record_failure(self, provider: str, reason: str) -> None:
        """Persist the latest provider failures as actionable routing data."""
        with self._lock:
            self._failures.append(
                {
                    "provider": provider,
                    "reason": reason,
                    "ts": int(self._now()),
                }
            )
            self._failures = self._failures[-100:]
            self._save()

    # ------------------------------------------------------------------ #
    # Status — remaining capacity for every declared limit
    # ------------------------------------------------------------------ #

    def status(self, providers: Optional[dict] = None) -> dict:
        """
        Returns remaining capacity for every limit a provider declared.
        Unset limits (None) are omitted from output.

        Shape per provider:
        {
          "used": { "rpm": 3, "tpm": 450, "rpd": 42, ... },
          "remaining": { "rpm": 57, "tpm": 5550, "rpd": 14358, ... },
          "resets_in": { "minute": "47s", "day": "6h 22m", "month": "29 days" }
        }
        """
        with self._lock:
            result = {}
            provider_map = providers or {}
            tracked = set(self._daily.keys()) | set(provider_map.keys())

            for pname in tracked:
                self._clean(pname)
                min_w  = self._minute_window.get(pname, deque())
                hour_w = self._hour_window.get(pname, deque())

                req_in_min  = len(min_w)
                tok_in_min  = sum(t for _, t in min_w)
                req_in_hour = len(hour_w)
                tok_in_hour = sum(t for _, t in hour_w)
                daily   = self._today_record(pname)
                monthly = self._month_record(pname)

                limits: Optional[ProviderLimits] = None
                if pname in provider_map:
                    limits = provider_map[pname].limits

                used = {
                    "rpm":         req_in_min,
                    "tpm":         tok_in_min,
                    "rph":         req_in_hour,
                    "tph":         tok_in_hour,
                    "rpd":         daily["requests"],
                    "tpd":         daily["tokens"],
                    "tpm_monthly": monthly["tokens"],
                }

                remaining = {}
                if limits:
                    field_map = {
                        "rpm":         limits.rpm,
                        "tpm":         limits.tpm,
                        "rph":         limits.rph,
                        "tph":         limits.tph,
                        "rpd":         limits.rpd,
                        "tpd":         limits.tpd,
                        "tpm_monthly": limits.tpm_monthly,
                    }
                    for key, cap in field_map.items():
                        if cap is not None:
                            remaining[key] = max(0, cap - used[key])

                resets = self._reset_times(limits)
                result[pname] = {
                    "used":      {k: v for k, v in used.items() if v > 0},
                    "remaining": remaining,
                    "resets_in": resets["labels"],
                    "reset_seconds": resets["seconds"],
                }

            return result

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _clean(self, provider: str) -> None:
        now = self._now()
        for window, cutoff in [
            (self._minute_window, 60),
            (self._hour_window,   3600),
        ]:
            if provider in window:
                w = window[provider]
                while w and now - w[0][0] > cutoff:
                    w.popleft()

    def _today_record(self, provider: str) -> dict:
        today = str(datetime.now(timezone.utc).date())
        if provider not in self._daily or self._daily[provider].get("date") != today:
            self._daily[provider] = {"date": today, "tokens": 0, "requests": 0}
        return self._daily[provider]

    def _month_record(self, provider: str) -> dict:
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        if provider not in self._monthly or self._monthly[provider].get("month") != month:
            self._monthly[provider] = {"month": month, "tokens": 0, "requests": 0}
        return self._monthly[provider]

    @classmethod
    def _reset_times(cls, limits: Optional[ProviderLimits] = None) -> dict:
        minute = cls._seconds_until_next_minute()
        hour = cls._seconds_until_next_hour()
        day = cls._seconds_until_day_reset(limits)
        month = cls._seconds_until_month_reset(limits)

        return {
            "labels": {
                "minute": cls._format_duration(minute),
                "hour": cls._format_duration(hour),
                "day": cls._format_duration(day),
                "month": cls._format_duration(month),
            },
            "seconds": {
                "minute": minute,
                "hour": hour,
                "day": day,
                "month": month,
            },
        }

    @staticmethod
    def _seconds_until_next_minute() -> int:
        now = datetime.now(timezone.utc)
        return 60 - now.second if now.second else 60

    @staticmethod
    def _seconds_until_next_hour() -> int:
        now = datetime.now(timezone.utc)
        next_hour = (now + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
        return max(1, int(math.ceil((next_hour - now).total_seconds())))

    @staticmethod
    def _seconds_until_day_reset(limits: Optional[ProviderLimits] = None) -> int:
        now = datetime.now(timezone.utc)
        reset_hour = (limits.daily_reset_hour_utc if limits else 0) % 24
        reset = now.replace(hour=reset_hour, minute=0, second=0, microsecond=0)
        if reset <= now:
            reset += timedelta(days=1)
        return max(1, int(math.ceil((reset - now).total_seconds())))

    @staticmethod
    def _seconds_until_month_reset(limits: Optional[ProviderLimits] = None) -> int:
        now = datetime.now(timezone.utc)
        reset_day = limits.monthly_reset_day if limits else 1
        reset_hour = (limits.monthly_reset_hour_utc if limits else 0) % 24

        year, month = now.year, now.month
        reset = datetime(year, month, reset_day, reset_hour, tzinfo=timezone.utc)
        if reset <= now:
            if month == 12:
                year, month = year + 1, 1
            else:
                month += 1
            reset = datetime(year, month, reset_day, reset_hour, tzinfo=timezone.utc)
        return max(1, int(math.ceil((reset - now).total_seconds())))

    @staticmethod
    def _format_duration(seconds: int | float) -> str:
        if math.isinf(seconds):
            return "never"
        seconds = int(math.ceil(seconds))
        if seconds < 60:
            return f"{seconds}s"
        minutes, sec = divmod(seconds, 60)
        if minutes < 60:
            return f"{minutes}m {sec}s"
        hours, minutes = divmod(minutes, 60)
        if hours < 24:
            return f"{hours}h {minutes}m"
        days, hours = divmod(hours, 24)
        return f"{days}d {hours}h"

    @staticmethod
    def _capacity_result(
        available: bool,
        wait_seconds: float,
        scope: str,
        limit: Optional[str],
        reason: str,
    ) -> dict:
        return {
            "available": available,
            "wait_seconds": wait_seconds,
            "scope": scope,
            "limit": limit,
            "reason": reason,
        }

    def _load(self) -> tuple[dict, dict, list]:
        if not self._persist or self._state_file is None:
            return {}, {}, []
        if self._state_file.exists():
            try:
                data = json.loads(self._state_file.read_text())
                if "daily" in data or "monthly" in data:
                    return data.get("daily", {}), data.get("monthly", {}), data.get("failures", [])
                return data, {}, []
            except Exception:
                return {}, {}, []
        return {}, {}, []

    def _save(self) -> None:
        if not self._persist or self._state_file is None:
            return
        try:
            payload = {
                "daily": self._daily,
                "monthly": self._monthly,
                "failures": self._failures[-100:],
            }
            self._state_file.write_text(json.dumps(payload, indent=2))
        except Exception:
            pass
