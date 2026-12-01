#!/usr/bin/env bash
# Runs the DeepInfer-to-tessera model bridge against a tessera
# checkout (see docs/TESSERA.md).
#
# Requirements:
#   * a tessera checkout, by default cloned as a sibling of this
#     repository:
#         git clone --depth 1 https://github.com/kindlingai/tessera.git \
#             "$(dirname "$0")/../../tessera-src"
#     (or pointed at with TESSERA_SRC and symlinked there — the bridge
#     crate's path dependencies go through
#     scripts/tessera-bridge/../../../tessera-src)
#   * a Rust toolchain (>= 1.85, edition-2024 capable: the tessera
#     crates use it).
#
# Everything else is built on demand. Artifacts land in
# scripts/tessera-bridge/target/tessera-bridge/ (graph JSON, our mapped
# description, the weights manifest).
set -euo pipefail
cd "$(dirname "$0")"

DEFAULT_SRC="../../../tessera-src"
if [ ! -d "${DEFAULT_SRC}/engine/ir/graph" ]; then
    TESSERA_SRC="${TESSERA_SRC:-}"
    if [ -n "${TESSERA_SRC}" ] && [ -d "${TESSERA_SRC}/engine/ir/graph" ]; then
        ln -sfn "$(cd "${TESSERA_SRC}" && pwd)" ../../../tessera-src
    else
        echo "tessera-bridge: no tessera checkout at ${DEFAULT_SRC}" >&2
        echo "  clone one:   git clone --depth 1 https://github.com/kindlingai/tessera.git ../../tessera-src" >&2
        echo "  or point at: TESSERA_SRC=/path/to/tessera $0" >&2
        exit 1
    fi
fi

# The bridge is a standalone crate on purpose (it links both sides).
exec cargo run --release -- "$@"
