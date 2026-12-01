#!/usr/bin/env bash
# Prepare the pinned Agent-only runtime on the developer PC's Ubuntu / WSL.
# Do not run on the borrowed G1 internal PC. Does not launch an Agent or robot.
set -euo pipefail

readonly DIMOS_REF="952431b5f0021a9e26906f5b385a9ddba1779504"
PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${G1_DIMOS_RUNTIME_DIR:-${XDG_DATA_HOME:-${HOME}/.local/share}/g1-handsign-dimos/${DIMOS_REF}}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: bash bootstrap_linux.sh [--runtime-dir PATH] [--dry-run]

Prepares a fixed dimOS checkout and its dedicated Python 3.12 environment.
Uses its unmodified uv.lock with only agents and cpu extras; disables default
development groups. It does not invoke the broad official dev installer.
No CUDA, Git LFS assets, replay, sysctl or networking setup is requested.
Missing build/runtime system dependencies are installed through Ubuntu apt.
The core still includes sizable Open3D/Rerun packages; allow several GB free.
No LLM credential is read and no Agent, camera, microphone, or robot is started.
--dry-run prints the intended commands without installing or creating files.
EOF
}

while (($#)); do
  case "$1" in
    --runtime-dir) [[ $# -ge 2 && -n "$2" ]] || { echo 'Missing runtime directory' >&2; exit 2; }; RUNTIME_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ "$DRY_RUN" != 1 ]]; then
  [[ "$(uname -s)" == Linux ]] || { echo 'Run this preparation in Ubuntu / WSL, not Windows Git Bash.' >&2; exit 1; }
  [[ -f /etc/os-release ]] || { echo 'Ubuntu release information is required.' >&2; exit 1; }
  # shellcheck disable=SC1091
  . /etc/os-release
  [[ "${ID:-}" == ubuntu ]] || { echo 'This preparation currently targets Ubuntu 22.04 or later.' >&2; exit 1; }
  [[ "${VERSION_ID%%.*}" -ge 22 ]] || { echo 'Ubuntu 22.04 or later is required.' >&2; exit 1; }
fi

run() {
  if [[ "$DRY_RUN" == 1 ]]; then printf '[dry-run]'; printf ' %q' "$@"; printf '\n'; else "$@"; fi
}

# git/curl must exist before using the cached source or downloading uv. Keep
# system packages to the C++ build and declared core/agents runtime libraries.
# Unlike the official broad installer this omits pre-commit, graphviz and LFS.
SYSTEM_PACKAGES=(ca-certificates curl git g++ pkg-config libturbojpeg0-dev
  libgl1 libegl1 libglib2.0-0 libportaudio2 libgfortran5 libusb-1.0-0)
# uv reuses Ubuntu 24.04's Python 3.12; its headers are a separate apt package.
# On older Ubuntu, uv downloads Python 3.12 including the build headers instead.
if [[ -x /usr/bin/python3.12 ]]; then SYSTEM_PACKAGES+=(python3.12-dev); fi
NEEDED_PACKAGES=()
for package in "${SYSTEM_PACKAGES[@]}"; do
  if [[ "$DRY_RUN" == 1 ]] || ! { dpkg-query -W -f='${Status}\n' "$package" "${package}t64" 2>/dev/null || true; } | grep -qx 'install ok installed'; then
    NEEDED_PACKAGES+=("$package")
  fi
done
if ((${#NEEDED_PACKAGES[@]})); then
  PRIVILEGE=()
  if [[ "$EUID" != 0 ]]; then
    PRIVILEGE=(sudo)
    if [[ "$DRY_RUN" != 1 ]]; then
      command -v sudo >/dev/null || { echo 'Install the listed system packages as root, then rerun.' >&2; exit 1; }
      sudo -n true || { echo 'Authorize sudo in this Linux session first, or run preparation as root.' >&2; exit 1; }
    fi
  fi
  run "${PRIVILEGE[@]}" apt-get update
  run "${PRIVILEGE[@]}" env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get install -y --no-install-recommends "${NEEDED_PACKAGES[@]}"
fi

SOURCE_DIR="${RUNTIME_DIR}/source"
CACHED_SOURCE="${PACKAGE_DIR}/.runtime/source"
CLONE_FROM="https://github.com/dimensionalOS/dimos.git"
if [[ -d "$CACHED_SOURCE/.git" ]]; then
  [[ "$(git -C "$CACHED_SOURCE" rev-parse HEAD)" == "$DIMOS_REF" ]] || { echo 'Cached dimOS commit does not match the reviewed version.' >&2; exit 1; }
  [[ -z "$(git -C "$CACHED_SOURCE" status --porcelain)" ]] || { echo 'Cached dimOS source has local edits; inspect it before proceeding.' >&2; exit 1; }
  CLONE_FROM="$CACHED_SOURCE"
fi

if [[ ! -d "$SOURCE_DIR/.git" ]]; then
  [[ ! -e "$SOURCE_DIR" ]] || { echo 'The target source directory already exists and is not a Git checkout.' >&2; exit 1; }
  run mkdir -p -- "$RUNTIME_DIR"
  run env GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout --no-hardlinks "$CLONE_FROM" "$SOURCE_DIR"
  run env GIT_LFS_SKIP_SMUDGE=1 git -C "$SOURCE_DIR" checkout --detach "$DIMOS_REF"
elif [[ "$(git -C "$SOURCE_DIR" rev-parse HEAD)" != "$DIMOS_REF" ]]; then
  echo 'Runtime checkout differs from the reviewed version; it was not changed.' >&2
  exit 1
fi
if [[ "$DRY_RUN" != 1 ]]; then
  [[ -z "$(git -C "$SOURCE_DIR" status --porcelain)" ]] || { echo 'Runtime source has local edits; inspect it before installing.' >&2; exit 1; }
fi

UV_BIN="$(command -v uv || true)"
if [[ -z "$UV_BIN" ]]; then
  UV_BIN="$RUNTIME_DIR/tools/uv"
  if [[ ! -x "$UV_BIN" ]]; then
    run mkdir -p -- "$RUNTIME_DIR/tools"
    run curl --proto '=https' --tlsv1.2 --fail --show-error --location --retry 2 \
      https://astral.sh/uv/install.sh -o "$RUNTIME_DIR/uv-installer.sh"
    run env UV_INSTALL_DIR="$RUNTIME_DIR/tools" UV_NO_MODIFY_PATH=1 sh "$RUNTIME_DIR/uv-installer.sh"
  fi
fi
run "$UV_BIN" --version
# --no-default-groups is essential: this source's default tests group includes
# project-deps, PyTorch/CUDA, perception, learning and simulator dependencies.
# --locked preserves the reviewed lock and fails rather than updating it.
run env GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT="$SOURCE_DIR/.venv" \
  "$UV_BIN" sync --project "$SOURCE_DIR" --locked --python 3.12 \
  --no-default-groups --extra agents --extra cpu
run "$UV_BIN" pip install --python "$SOURCE_DIR/.venv/bin/python" --no-deps "$PACKAGE_DIR"
# The upstream Open3D lock omits its wheel's ipywidgets requirement. All added
# packages are pinned separately; --no-deps preserves the upstream environment.
run "$UV_BIN" pip install --python "$SOURCE_DIR/.venv/bin/python" --no-deps \
  --requirement "$PACKAGE_DIR/requirements-linux-compat.txt"
run "$UV_BIN" pip check --python "$SOURCE_DIR/.venv/bin/python"
run "$SOURCE_DIR/.venv/bin/dimos" --help
run "$SOURCE_DIR/.venv/bin/python" -c 'from dimos.agents.agent import Agent; print("Agent import OK; no Agent was started")'
printf '\nPrepared commands for commit %s. Agent startup is a separate step.\n' "$DIMOS_REF"
printf 'Runtime directory: %s\n' "$RUNTIME_DIR"
if [[ "$DRY_RUN" == 1 ]]; then printf 'Dry-run only: no installation or dimOS execution was performed.\n'; fi
