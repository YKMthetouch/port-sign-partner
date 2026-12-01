"""Read the local capability URL without echoing it in errors or logs."""
from __future__ import annotations

import json
from pathlib import Path
import re
from urllib.parse import urlsplit

EXPECTED_TOOLS = frozenset({"get_handsign_state", "get_handsign_events", "cancel_pending_handsign", "propose_port_task"})
REFERENCE_COMMIT = "952431b5f0021a9e26906f5b385a9ddba1779504"


def load_connection(path: str | Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise ValueError("Could not read the local bridge connection file") from None
    if not isinstance(value, dict):
        raise ValueError("Bridge connection must be an object")
    url = value.get("mcp_server_url")
    if not isinstance(url, str):
        raise ValueError("Bridge connection is missing mcp_server_url")
    # urlsplit silently strips some controls. Validate the original string so
    # a later HTTP exception cannot echo an otherwise accepted capability URL.
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in url):
        raise ValueError("Bridge URL contains unsupported characters")
    try:
        parts = urlsplit(url)
        valid = (parts.scheme == "http" and parts.hostname in {"127.0.0.1", "localhost", "::1"}
                 and parts.port is not None and 0 < parts.port < 65536
                 and parts.username is None and parts.password is None
                 and not parts.query and not parts.fragment
                 and re.fullmatch(r"/mcp/[A-Za-z0-9_-]{32,128}", parts.path))
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("Bridge URL must be a protected HTTP endpoint on loopback")
    names = value.get("tool_names")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("Bridge tool_names must be a list of names")
    if set(names) != EXPECTED_TOOLS or len(names) != len(EXPECTED_TOOLS):
        raise ValueError("Bridge advertises a different tool allowlist")
    if value.get("dimos_reference_commit") != REFERENCE_COMMIT:
        raise ValueError("Bridge dimOS reference commit differs from the reviewed version")
    return value
