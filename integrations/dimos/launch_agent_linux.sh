#!/usr/bin/env bash
# Optional standalone dimOS Agent, distinct from the current Codex chat path.
set -euo pipefail
readonly DIMOS_REF="952431b5f0021a9e26906f5b385a9ddba1779504"
PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${G1_DIMOS_RUNTIME_DIR:-${XDG_DATA_HOME:-${HOME}/.local/share}/g1-handsign-dimos/${DIMOS_REF}}"
SOURCE_DIR="${RUNTIME_DIR}/source"

if [[ "${1:-}" == --help ]]; then
  printf '%s\n' 'Set G1_DESK_MCP_CONFIG to the private connection file and OPENAI_API_KEY for a separate standalone LLM.' \
    'Then run: bash launch_agent_linux.sh' \
    'This does not use the current Codex chat authentication. It starts only the task-proposal Agent.'
  exit 0
fi
[[ $# == 0 ]] || { echo 'This fixed launcher accepts no additional robot blueprints or CLI arguments.' >&2; exit 2; }
[[ "$(uname -s)" == Linux ]] || { echo 'The standalone Agent requires the prepared Linux runtime.' >&2; exit 1; }
[[ -x "$SOURCE_DIR/.venv/bin/dimos" ]] || { echo 'Prepare the separate dimOS runtime first.' >&2; exit 1; }
[[ "$(git -C "$SOURCE_DIR" rev-parse HEAD)" == "$DIMOS_REF" ]] || { echo 'Unexpected dimOS source version.' >&2; exit 1; }
[[ -n "${G1_DESK_MCP_CONFIG:-}" && -f "$G1_DESK_MCP_CONFIG" ]] || { echo 'Set G1_DESK_MCP_CONFIG to the existing local connection file.' >&2; exit 1; }
[[ -n "${OPENAI_API_KEY:-}" ]] || { echo 'Standalone LLM credentials are not configured. The current Codex conversation can still propose tasks through the bridge.' >&2; exit 1; }
"$SOURCE_DIR/.venv/bin/python" "$PACKAGE_DIR/verify_client.py" --connection "$G1_DESK_MCP_CONFIG" \
  --output "$RUNTIME_DIR/connection-check.json"
export G1_DESK_MCP_CONFIG
exec "$SOURCE_DIR/.venv/bin/dimos" run g1-handsign-observer.planner
