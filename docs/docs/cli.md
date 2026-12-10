---
id: cli
title: CLI reference
---

```sh
ipxml check --ipxml app.ipxml
ipxml cc --ipxml app.ipxml --out app.ipxmodel.import
ipxml inspect app.ipxmodel.import
ipxml predict app.ipxmodel.import --input input.json
ipxml run app.ipxmodel.import
ipxml run app.ipxmodel.import --serve --port 7860
ipxml editor [app.ipxml]
ipxml info app.ipxmodel.import [--json]
ipxml template app.ipxmodel.import
ipxml bench app.ipxmodel.import --input input.json [--warmup 3] [--iterations 20] [--json]
ipxml init model.onnx [--name my-app]
ipxml completions bash|zsh|fish|powershell|elvish
```

| Command | Behavior |
| --- | --- |
| check | Validate manifest references and read project-local model/asset files; does not validate ONNX graph semantics |
| cc | Create a new bundle; existing files are never overwritten |
| inspect | Print parsed bundle manifest as JSON without executing the model |
| predict | Load bundle and execute the same pipeline as the UI; output JSON |
| run | Open desktop UI, or local browser with --serve |
| editor | Open the graphical manifest editor |
| info | Summarize a bundle: size, models with tensor types and shapes, declared inputs and outputs; `--json` for tooling |
| template | Print an example `predict` input generated from the manifest (field defaults, first choice, zeros) |
| bench | Run warmup and timed iterations on a warm session; report mean, min, p50, p95, p99, max and throughput |
| init | Write a starter `<model>.ipxml` next to an ONNX file, inferring inputs and outputs; never overwrites |
| completions | Print a shell completion script |

For `predict`, provide a JSON object keyed by declared input IDs. Numbers, numeric arrays and booleans are supported; all inputs must be supplied. Numeric arrays must match declared field counts and explicit tensor shape. Media inputs and outputs are not supported by this command. Errors exit with nonzero status.

`predict` options: `--input -` reads standard input; `--compact` prints single-line JSON; `--output FILE` writes to a new file (existing files are never overwritten); `--batch` treats the input as JSON Lines and prints one result line per request, reusing one warm session.

```sh
ipxml template app.ipxmodel.import | ipxml predict app.ipxmodel.import --input - --compact
ipxml predict app.ipxmodel.import --input requests.jsonl --batch --output results.jsonl
```

Browser mode also serves a local JSON API with the same origin checks as the page: `GET /api/info`, `GET /api/template` and `POST /api/predict` (body and result shapes match `ipxml predict`; errors return `{"error": "..."}`).

Browser mode binds to `127.0.0.1` and defaults to port 7860. Use `/health` for a local readiness response. It is not a public or authenticated server.

If `--out` is omitted, the compiler uses the model filename stem and the `.ipxmodel.import` extension. Paths must be relative to the source manifest directory. The `ipxml-cc cc` compatibility binary remains available.
