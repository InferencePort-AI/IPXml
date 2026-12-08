---
id: runtime
title: Runtime
---

The runtime loads a bundle, builds the interface, runs preprocessing, invokes ONNX Runtime, and applies postprocessing/decoding.

```sh
ipxml run path/to/model.ipxmodel.import
ipxml run path/to/model.ipxmodel.import --serve --port 7860
ipxml predict path/to/model.ipxmodel.import --input input.json
```

Browser mode is loopback-only: open http://127.0.0.1:7860. Do not expose this server to the public network. It has no authentication or model isolation. Uploads are limited to 8 MiB per request and removed after normal request completion. Media output playback is currently desktop-only.

Numeric JSON predictions support scalar numbers, boolean controls and arrays of numbers. Explicit ONNX input bindings are recommended. Text tokenization and arbitrary tensor data types are not implemented by this runner.

If `models` is present, the runtime executes them in order. Earlier model outputs can feed later models via `source: model_id:output_name`. The compiler checks that dependencies point to an earlier model; ONNX execution checks actual input and output compatibility.
