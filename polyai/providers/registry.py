"""
Auto-discovery registry.

Scans the providers/ directory at import time.
Any .py file that contains a class extending BaseProvider with a string `name`
attribute is automatically registered — no manual list anywhere.

Add provider  → drop a file here
Remove provider → delete the file (and the env key)
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from pathlib import Path
from typing import Type

from .base import BaseProvider

_SKIP = {"base", "config", "registry"}


def _discover() -> dict[str, Type[BaseProvider]]:
    providers_dir = Path(__file__).parent
    found: dict[str, Type[BaseProvider]] = {}

    for _, module_name, _ in pkgutil.iter_modules([str(providers_dir)]):
        if module_name in _SKIP:
            continue
        try:
            module = importlib.import_module(f".{module_name}", package=__package__)
        except Exception as exc:
            # Bad import = warn but don't crash the whole library
            import warnings
            warnings.warn(f"[polyai] Could not load provider module '{module_name}': {exc}")
            continue

        for _, cls in inspect.getmembers(module, inspect.isclass):
            if (
                cls is not BaseProvider
                and issubclass(cls, BaseProvider)
                and isinstance(getattr(cls, "name", None), str)
            ):
                found[cls.name] = cls

    return found


# Populated once at import — treat as read-only
PROVIDER_CLASSES: dict[str, Type[BaseProvider]] = _discover()
