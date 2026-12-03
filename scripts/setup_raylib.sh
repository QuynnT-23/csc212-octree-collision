#!/usr/bin/env bash
set -euo pipefail

RAYLIB_DIR="third_party/raylib"

if [ ! -d "$RAYLIB_DIR" ]; then
    mkdir -p third_party
    git clone --depth 1 --branch 5.5 https://github.com/raysan5/raylib.git "$RAYLIB_DIR"
fi

if [ ! -f "$RAYLIB_DIR/src/libraylib.a" ]; then
    make -C "$RAYLIB_DIR/src" PLATFORM=PLATFORM_DESKTOP -j4
fi

echo "raylib ready at $RAYLIB_DIR/src/libraylib.a"
