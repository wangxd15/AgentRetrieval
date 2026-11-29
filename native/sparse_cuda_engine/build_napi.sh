#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUT_FILE="${BUILD_DIR}/sparse_cuda_napi.node"
SRC_FILE="${SCRIPT_DIR}/src/sparse_cuda_napi.cc"

resolve_node_bin() {
  if [[ -n "${NODE_BIN:-}" && -x "${NODE_BIN}/node" ]]; then
    echo "${NODE_BIN}/node"
    return 0
  fi
  if command -v node >/dev/null 2>&1; then
    echo "$(command -v node)"
    return 0
  fi
  if [[ -x "${REPO_ROOT}/agent/scripts/with-node.sh" ]]; then
    "${REPO_ROOT}/agent/scripts/with-node.sh" node -e "console.log(process.execPath)"
    return 0
  fi
  return 1
}

NODE_EXE="$(resolve_node_bin)"
NODE_INCLUDE="${NODE_INCLUDE_DIR:-$("${NODE_EXE}" -e 'const path=require("node:path"); console.log(path.resolve(process.execPath, "../../include/node"))')}"

if [[ ! -f "${NODE_INCLUDE}/node_api.h" ]]; then
  for cand in /usr/include/node /usr/local/include/node /opt/homebrew/include/node; do
    if [[ -f "${cand}/node_api.h" ]]; then
      NODE_INCLUDE="${cand}"
      break
    fi
  done
fi

if [[ ! -f "${NODE_INCLUDE}/node_api.h" ]]; then
  echo "ERROR: Could not locate node_api.h (checked ${NODE_INCLUDE})" >&2
  exit 1
fi

mkdir -p "${BUILD_DIR}"

OS_NAME="$(uname -s)"
if [[ "${OS_NAME}" == "Darwin" ]]; then
  CXX="${CXX:-clang++}"
  CXXFLAGS=(-O3 -std=c++17 -shared -fPIC -undefined dynamic_lookup)
elif [[ "${OS_NAME}" == "Linux" ]]; then
  CXX="${CXX:-g++}"
  CXXFLAGS=(-O3 -march=native -std=c++17 -shared -fPIC -ldl)
else
  echo "ERROR: Unsupported OS '${OS_NAME}'. Only Linux and macOS are supported." >&2
  exit 1
fi

"${CXX}" "${CXXFLAGS[@]}" -I"${NODE_INCLUDE}" -I"${SCRIPT_DIR}/include" "${SRC_FILE}" -o "${OUT_FILE}"
echo "Built ${OUT_FILE} (${OS_NAME}, ${CXX}, include=${NODE_INCLUDE})"
