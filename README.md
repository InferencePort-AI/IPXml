# IPXml

**Package an ONNX model as a usable application.**

IPXml is a Rust-based toolchain for turning exported machine-learning models into portable application bundles. Describe your model, input controls, tensor transformations and output presentation in a YAML-based `.ipxml` manifest. Compile once, then run the resulting bundle in a desktop interface, a local browser, or a headless script.

**Status: developer preview.** This repository is not a managed cloud service. Support is focused on compatible ONNX models with float32 tensor inputs; arbitrary AI models, production multitenancy and automatic text tokenization are not promised.

## Run a real example

The included support workload demo uses a tiny deterministic ONNX graph. It runs without API keys and returns a reproducible result.

```sh
cargo build --locked --bin ipxml
target/debug/ipxml check --ipxml examples/workload/app.ipxml
target/debug/ipxml cc --ipxml examples/workload/app.ipxml --out workload.ipxmodel.import
target/debug/ipxml predict workload.ipxmodel.import --input examples/workload/input.json
```

Expected output:

```json
{
  "estimate": 17.0
}
```

Open a generated browser interface:

```sh
target/debug/ipxml run workload.ipxmodel.import --serve --port 7860
```

Visit http://127.0.0.1:7860. Change the numeric inputs and run the model again. To open the native desktop interface instead, omit `--serve`. On Windows the executable is `target\debug\ipxml.exe`.

Use a fresh output path when compiling; the compiler intentionally refuses to overwrite existing files.

## How it works

| Step | Component | What it does |
| --- | --- | --- |
| Describe | `app.ipxml` | Model references, input controls, preprocessing, outputs and layout |
| Validate | `ipxml check` | Checks manifest structure, references and project-local assets |
| Package | `ipxml cc` | Combines manifest, ONNX model and assets into a single ZIP-based bundle |
| Inspect | `ipxml inspect` | Reads a bundle's manifest without executing its model |
| Run | `ipxml run` / `ipxml predict` | Native UI, local browser or numeric JSON inference |

The same pipeline runner is used by the desktop, browser and headless interfaces. Ordered multi-model pipelines, typed tensor operations and conditional rules are also supported, subject to model compatibility.

## Examples and documentation

- [Deterministic workload demo](examples/workload/README.md)
- [MNIST image classifier](examples/mnist/app.ipxml)
- [Inception v3 image classifier](examples/inception_v3/app.ipxml)
- [Schema reference](docs/docs/schema.md) · [CLI reference](docs/docs/cli.md)
- [Product overview and pilot plan](docs/docs/product.md) · [Security and limitations](SECURITY.md)

Install Rust via rustup (the repository pins Rust 1.94.0) and a platform C/C++ build toolchain. Cargo resolves native GUI and ONNX Runtime dependencies at build time; some platforms may need additional system libraries. See the [getting started guide](docs/docs/getting-started.md).

IPXml is developed as an independent deployment toolchain. Hosted orchestration, authenticated sharing, GPU execution guarantees and support for arbitrary model formats are future work, not current release claims.
