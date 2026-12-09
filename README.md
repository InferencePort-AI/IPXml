# IPXml

A standalone declarative inference language and native ONNX runtime.

IPXml is a Rust-based declarative inference language and execution engine. It is designed to express the model adapter — input conversion, preprocessing, graph composition and output decoding — without a custom Python inference script. Describe models, tensor transformations, inference pipelines and outputs in a typed YAML recipe or compile REPY source to the same format. Application manifests and bundles provide an additional local execution path. Desktop and browser interfaces are optional consumers of the same engine.

**Status: developer preview.** IPXml is a standalone single-deployment runtime for local and self-hosted use. Typed recipes support native numeric tensors, tokenization, cached generation, bounded control flow and CPU batching. Accelerator execution requires hardware-specific validation. Native graph execution is not sandboxed.

## Deploy a model with minimal configuration

```yaml
name: my-model
model:
  path: model.onnx
```

```sh
cargo build --locked --release -p ipxml-engine --features server --bin ipxml-serve
cargo build --locked --release -p ipxml-cc
target/release/ipxml-cc cc --ipxml app.ipxml --out deployment.ipxmodel
# Inject IPXML_API_KEY via your secret manager.
target/release/ipxml-serve --bundle deployment.ipxmodel --workers 2 --threads 2
```

A compatible model's inputs and outputs are inferred from its graph if omitted. The server keeps ONNX sessions warm, supports concurrent independent workers, exposes authenticated prediction and metadata endpoints, and provides readiness probes for an external scheduler. [Deployment reference](docs/docs/deployment.md).

For large graphs and external weights, run directly from a staged repository using `ipxml-serve --manifest app.ipxml --artifact-root /models/snapshot`. This path does not require packaging model weights into a ZIP. See the deployment reference for per-binding transforms, constants and a split-model example.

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
- [Runtime capabilities](docs/docs/product.md) · [Security and limitations](SECURITY.md)

Install Rust via rustup (the repository pins Rust 1.94.0) and a platform C/C++ build toolchain. Cargo resolves native GUI and ONNX Runtime dependencies at build time; some platforms may need additional system libraries. See the [getting started guide](docs/docs/getting-started.md).

IPXml runs locally or on infrastructure you operate. Machine provisioning, fleet orchestration and tenant isolation are outside the runtime's scope.

## Typed recipes

Use the opt-in `recipe_version: 1` language for named typed tensors, native tokenizer processing, graph invocations, bounded recurrent state, image/audio adapters and advanced graph options. Existing `.ipxml` manifests remain supported. See [Typed inference recipes](docs/docs/recipes.md) for examples, artifact staging, CLI and streaming. See [REPY compiler plugin](docs/docs/repy.md) for the optional source-language frontend. Accelerator execution requires hardware-specific validation.
