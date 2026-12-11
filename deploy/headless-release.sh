#!/usr/bin/env bash
set -euo pipefail
apt-get update
apt-get install -y --no-install-recommends pkg-config libssl-dev ca-certificates python3 python3-venv libstdc++6
cargo build --locked --release -p ipxml-engine --features server --bin ipxml-serve --bin ipxml-recipe
root="$(mktemp -d)"
trap 'rm -rf "$root"' EXIT
mkdir -p "$root/bin" "$root/lib" "$root/wheels" dist/headless
cp target/release/ipxml-serve target/release/ipxml-recipe "$root/bin/"
find -L target/release -maxdepth 3 -type f -name 'libonnxruntime*.so*' -exec cp -L {} "$root/lib/" \;
python3 -m venv "$root/venv"
"$root/venv/bin/pip" wheel --wheel-dir "$root/wheels" ./.repy-sdk ./plugins/repy
"$root/venv/bin/pip" install --no-index --find-links "$root/wheels" ipxml-repy
"$root/venv/bin/repy" examples/recipes/minilm.repy --plugin ipxml --target ipxml -o "$root/example.recipe.yaml"
export LD_LIBRARY_PATH="$root/lib"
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
