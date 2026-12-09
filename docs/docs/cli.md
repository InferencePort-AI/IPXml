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
```

| Command | Behavior |
| --- | --- |
| check | Validate manifest references and read project-local model/asset files; does not validate ONNX graph semantics |
| cc | Create a new bundle; existing files are never overwritten |
| inspect | Print parsed bundle manifest as JSON without executing the model |
| predict | Load bundle and execute the same pipeline as the UI; output JSON |
| run | Open desktop UI, or local browser with --serve |
| editor | Open the graphical manifest editor |

For `predict`, provide a JSON object keyed by declared input IDs. Numbers, numeric arrays and booleans are supported; all inputs must be supplied. Numeric arrays must match declared field counts and explicit tensor shape. Media inputs and outputs are not supported by this command. Errors exit with nonzero status.

Browser mode binds to `127.0.0.1` and defaults to port 7860. Use `/health` for a local readiness response. It is not a public or authenticated server.

If `--out` is omitted, the compiler uses the model filename stem and the `.ipxmodel.import` extension. Paths must be relative to the source manifest directory. The `ipxml-cc cc` compatibility binary remains available.
