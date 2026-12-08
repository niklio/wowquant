#!/bin/sh
set -eu
cd "$(dirname "$0")"
output=$(mktemp ./replay.XXXXXX)
trap 'rm -f "$output"' EXIT HUP INT TERM
clang -std=c11 -O3 -ffp-contract=off -dynamiclib replay.c -o "$output"
mv "$output" replay.dylib
