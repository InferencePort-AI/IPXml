#!/usr/bin/env bash
set -euo pipefail
apt-get update
apt-get install -y --no-install-recommends pkg-config libssl-dev ca-certificates python3 python3-venv libstdc++6
cargo build --locked --release -p ipxml-engine --features server --bin ipxml-serve --bin ipxml-recipe
root="$(mktemp -d)"
trap 'rm -rf "$root"' EXIT
mkdir -p "$root/bin" "$root/lib" "$root/wheels" dist/headless
cp target/release/ipxml-serve target/release/ipxml-recipe "$root/bin/"
find -L target/release -type f -name 'libonnxruntime*.so*' -exec cp -L {} "$root/lib/" \;
python3 -m venv "$root/venv"
"$root/venv/bin/pip" install --only-binary=:all: "setuptools==84.2.1" "wheel==0.45.1"
"$root/venv/bin/pip" wheel --no-build-isolation --no-deps --wheel-dir "$root/wheels" ./.repy-sdk ./plugins/repy
"$root/venv/bin/pip" install --no-index --find-links "$root/wheels" ipxml-repy
"$root/venv/bin/repy" examples/recipes/minilm.repy --plugin ipxml --target ipxml -o "$root/example.recipe.yaml"
test -s "$root/example.recipe.yaml"
python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["recipe_version"] == 1 and isinstance(r["pipeline"],list) and r["pipeline"]' "$root/example.recipe.yaml"
# Resolve bundled libraries relative to the installed executable, not Cargo.
for name in ipxml-serve ipxml-recipe; do
  mv "$root/bin/$name" "$root/bin/$name.native"
  printf '#!/bin/sh\nset -eu\nhere=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\nexport LD_LIBRARY_PATH="$here/../lib"\nexec "$here/%s.native" "$@"\n' "$name" > "$root/bin/$name"
  chmod 755 "$root/bin/$name"
done
unset LD_LIBRARY_PATH
for bin in "$root/bin/"*.native; do
  ldd "$bin" | tee /tmp/ipxml-ldd.txt
  if grep -q "not found" /tmp/ipxml-ldd.txt; then LD_LIBRARY_PATH="$root/lib" ldd "$bin" | tee /tmp/ipxml-ldd.txt; ! grep -q "not found" /tmp/ipxml-ldd.txt; fi
done
"$root/bin/ipxml-serve" --help
"$root/bin/ipxml-recipe" --help
# Test the actual packaged runtime against a deterministic graph.
python3 examples/recipes/generate.py "$root/models"
cp examples/recipes/loop.yaml "$root/models/recipe.yaml"
export IPXML_API_KEY=distribution-test-key-not-for-production
"$root/bin/ipxml-serve" --recipe "$root/models/recipe.yaml" --artifact-root "$root/models" --bind 127.0.0.1:8082 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; rm -rf "$root"' EXIT
python3 scripts/smoke-recipe-server.py http://127.0.0.1:8082
kill "$pid"
wait "$pid" || true
tar -C "$root" -czf dist/headless/ipxml-headless-linux-x86_64.tar.gz bin lib wheels
(cd dist/headless && sha256sum ipxml-headless-linux-x86_64.tar.gz > SHA256SUMS)
