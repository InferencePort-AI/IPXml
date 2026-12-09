---
id: getting-started
title: Getting started
---

## Build from source

Install Rust via rustup (the repository pins Rust 1.94.0) and a platform C/C++ toolchain. Linux builds may require pkg-config, X11/Wayland and OpenGL development libraries. The build downloads ONNX Runtime dependencies.

```sh
git clone https://github.com/InferencePort-AI/IPXml.git
cd IPXml
cargo build --locked --bin ipxml
```

Commands below use the built binary directly. On Windows use `target\debug\ipxml.exe`; if you install the executable onto your PATH, use `ipxml` instead.

## Run the workload estimator

```sh
target/debug/ipxml check --ipxml examples/workload/app.ipxml
target/debug/ipxml cc --ipxml examples/workload/app.ipxml --out workload.ipxmodel.import
target/debug/ipxml inspect workload.ipxmodel.import
target/debug/ipxml predict workload.ipxmodel.import --input examples/workload/input.json
```

Expected numeric result: `{"estimate": 17.0}`. The example is a synthetic linear ONNX graph, not a trained operational forecasting model.

```sh
target/debug/ipxml run workload.ipxmodel.import --serve --port 7860
```

Open http://127.0.0.1:7860. To use the native desktop UI, omit `--serve`. Browser mode is local-only and intended for trusted bundles. The compiler refuses to overwrite existing output paths.

## Bring your own model

1. Export a compatible ONNX model with float32 tensor inputs and place it inside your project directory.
2. Create an `app.ipxml` manifest using the [schema reference](schema.md). Match ONNX input and output names explicitly.
3. Check and compile the project, then run it with known test inputs.
4. Transfer the bundle to a recipient with the compatible IPXml runtime installed.

For image models, specify input dimensions, layout, normalization and any label assets. IPXml can infer basic controls from some model signatures when inputs or outputs are omitted, but explicitly defined manifests are recommended for reliable handoffs.
