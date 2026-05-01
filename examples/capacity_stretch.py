"""
Offline capacity stretch test for PolyAI.

This does not call provider APIs. It uses provider files as the source of
context/rate/quota limits and runs the same router/tracker math as production.
"""

from __future__ import annotations

import argparse
import json

from polyai.providers import PROVIDER_CLASSES
from polyai.simulator import build_simulated_providers, simulate_capacity, sweep_capacity


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate PolyAI routing capacity without API calls.")
    parser.add_argument("--providers", default=",".join(sorted(PROVIDER_CLASSES)))
    parser.add_argument("--tokens", type=int, default=2048, help="Planned tokens per request: input + max output.")
    parser.add_argument("--duration", type=float, default=60.0, help="Simulated seconds.")
    parser.add_argument("--rps", type=float, default=1.0, help="Requests per second for a single run.")
    parser.add_argument("--sweep", default="", help="Comma-separated RPS values, e.g. 0.5,1,2,5.")
    parser.add_argument("--prefer", choices=["auto", "speed", "quality"], default="auto")
    parser.add_argument("--tools", action="store_true")
    parser.add_argument("--max-hold", type=float, default=30.0)
    args = parser.parse_args()

    names = [name.strip() for name in args.providers.split(",") if name.strip()]
    providers = build_simulated_providers(names)

    if args.sweep:
        rates = [float(value.strip()) for value in args.sweep.split(",") if value.strip()]
        results = sweep_capacity(
            providers=providers,
            token_count=args.tokens,
            rates=rates,
            duration_seconds=args.duration,
            has_tools=args.tools,
            prefer=args.prefer,
            max_hold_seconds=args.max_hold,
        )
        print(json.dumps([result.to_dict() for result in results], indent=2))
        return

    result = simulate_capacity(
        providers=providers,
        token_count=args.tokens,
        requests_per_second=args.rps,
        duration_seconds=args.duration,
        has_tools=args.tools,
        prefer=args.prefer,
        max_hold_seconds=args.max_hold,
    )
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
