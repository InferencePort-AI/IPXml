---
id: deployment
title: Inference server
---

IPXml's deployment runtime is a headless, persistent ONNX inference service. It does not require a GUI, Python environment or custom HTTP application. Each process hosts a single trusted deployment bundle and warms one or more independent session pipelines before accepting traffic.

## Configure and run

Build the server and compiler:

```bash
cargo build --locked --release -p ipxml-engine --features server --bin ipxml-serve
cargo build --locked --release -p ipxml-cc
```

A single-model configuration can be as small as:

```yaml
name: my-model
model:
  path: model.onnx
```

Place model.onnx next to app.ipxml. When inputs and outputs are omitted, the server infers graph names and shapes, exposing float32 tensor inputs and outputs. For production manifests declare names, types, preprocessing, output decoding and pipeline bindings explicitly.

```bash
ipxml-cc cc --ipxml app.ipxml --out deployment.ipxmodel
# Inject IPXML_API_KEY via your deployment secret manager (>=32 characters).
ipxml-serve --bundle deployment.ipxmodel --workers 2 --threads 2
```

Default address: http://127.0.0.1:8080. Use --bind to explicitly set a private container interface. In production, use a private network, TLS-terminating gateway and a deployment-specific secret; this process does not implement public TLS, tenancy, artifact verification or billing.

## HTTP interface

| Method | Path | Authentication |
| --- | --- | --- |
| GET | /health/live | None |
| GET | /health/ready | None |
| GET | /v1/metadata | Bearer |
| POST | /v1/predict | Bearer |

Use actual graph input names (or manifest input IDs). A request body is a JSON object with one field per input. For a float32 input named features:

```json
{"features":{"dtype":"float32","shape":[1,3],"data":[10,2,3]}}
```

Numeric scalar/vector inputs, explicit tensor shapes (including dynamic dimensions), and boolean/text/choice controls are supported. Text controls are not automatically tokenized. Raw tensors bypass image decoding and implicit image normalization; explicitly declared preprocessing operations still run. Output type tensor returns shape and complete float32 data. Label, score and scalar outputs remain available.

Responses include outputs and measured preprocessing, inference, extraction and postprocessing times. Timing excludes response transmission and is not a performance guarantee.

## Capacity and scaling

Set --workers to the number of independent warm pipelines and --threads to intra-operation threads per session. Each worker can hold a separate model copy: choose worker count from measured RAM and throughput. Requests unable to obtain a worker immediately return HTTP 503 with Retry-After rather than building an unbounded inference queue. Request bodies and tensor sizes are bounded. The host must also enforce ingress limits, total memory, CPU, timeouts and network access.

Build a deployment image or mount a trusted bundle into a generic runner image. Start replicas on demand, route only after readiness succeeds, and scale or terminate replicas through your orchestrator. IPXml does not itself provision infrastructure or autoscale.

## InferencePort integration contract

InferencePort should own the public API, identity, quotas, metering and scheduler. On deployment creation it validates the artifact, selects a machine profile, allocates an isolated replica and injects the internal bearer secret. The data plane routes inference to a ready replica and handles capacity errors using a bounded retry policy. An individual IPXml replica is not a multitenant service.

Current scope is float32 ONNX inference on the installed execution provider. CUDA/TensorRT, native integer token tensors, model generation loops, continuous batching, cancellation, GPU scheduling, container image publication and fleet autoscaling require further engineering and testing.
