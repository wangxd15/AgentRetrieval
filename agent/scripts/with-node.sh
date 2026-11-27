#!/usr/bin/env bash
set -euo pipefail

find_node_bin() {
  if [[ -n "${NODE_BIN:-}" && -x "${NODE_BIN}/node" ]]; then
    echo "${NODE_BIN}"
    return 0
  fi
  if command -v node >/dev/null 2>&1; then
    local ver
    ver=$(node -v | sed -E 's/^v([0-9]+).*/\1/' || echo "0")
    if [[ "${ver}" -ge 22 ]]; then
      dirname "$(command -v node)"
      return 0
    fi
  fi
  for candidate in \
    "$HOME/.local/share/fnm/node-versions"/v2[2-9]*/installation/bin \
    "$HOME/.local/share/fnm/node-versions"/v[3-9][0-9]*/installation/bin \
    "$HOME/.nvm/versions/node"/v2[2-9]*/bin \
    "$HOME/.nvm/versions/node"/v[3-9][0-9]*/bin; do
    if [[ -x "${candidate}/node" ]]; then
      echo "${candidate}"
      return 0
    fi
  done
  return 1
}

if resolved_bin="$(find_node_bin)"; then
  export PATH="${resolved_bin}:$HOME/.local/bin:${PATH}"
fi

exec "$@"
