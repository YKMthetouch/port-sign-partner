"""Load the unmodified reference McpAdapter with only dimOS utility shims.

Uses real requests. No Agent, framework runtime, SDK or robot module is loaded.
This verifies the pinned adapter's HTTP wire behavior, not full dimOS startup.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parent


def load_reference_adapter():
    try:
        import requests  # noqa: F401: require the actual installed HTTP package
    except ImportError:
        raise RuntimeError("This probe requires requests; use the existing system Python 3.12") from None
    source = ROOT / "vendor/mcp_adapter.py"
    manifest = json.loads((ROOT / "vendor/sources.json").read_text(encoding="utf-8"))
    entry = next(item for item in manifest["files"] if item["file"] == source.name)
    if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
        raise RuntimeError("Reference adapter hash does not match sources.json")
    names = ("dimos", "dimos.agents", "dimos.agents.mcp", "dimos.utils",
             "dimos.agents.mcp.constants", "dimos.utils.logging_config")
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in names}
    try:
        for name in names:
            module = ModuleType(name)
            module.__path__ = []
            sys.modules[name] = module
        constants = sys.modules["dimos.agents.mcp.constants"]
        constants.DEFAULT_MCP_TIMEOUT = 30
        constants.DEFAULT_MCP_URL = "http://localhost:9990/mcp"
        sys.modules["dimos.utils.logging_config"].setup_logger = logging.getLogger
        spec = importlib.util.spec_from_file_location("_pinned_dimos_mcp_adapter", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.McpAdapter, entry
    finally:
        for name, old in previous.items():
            if old is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
