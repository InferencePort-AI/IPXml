---
id: deployment
title: Inference server
---

IPXml's deployment runtime is a headless, persistent ONNX inference service. It does not require a GUI, Python environment or custom HTTP application. Each process hosts one trusted application manifest, bundle or typed recipe and warms one or more independent session pipelines before accepting traffic.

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

Default address: http://127.0.0.1:8080. Use --bind to explicitly set a private container interface. In production, use a private network, TLS-terminating gateway and a deployment-specific secret; this process does not implement public TLS, tenancy or billing. For typed recipes, optional declared-content verification is available via an artifact lock.

## HTTP interface

| Method | Path | Authentication |
| --- | --- | --- |
| GET | /health/live | None |
| GET | /health/ready | None |
| GET | /metrics | Bearer |
| GET | /v1/metadata | Bearer |
| POST | /v1/predict | Bearer |
| POST | /v1/stream | Bearer (typed recipes) |

Use actual graph input names (or manifest input IDs). A request body is a JSON object with one field per input. For a float32 input named features:

```json
{"features":{"dtype":"float32","shape":[1,3],"data":[10,2,3]}}
```

Numeric scalar/vector inputs, explicit tensor shapes (including dynamic dimensions), and boolean/text/choice controls are supported. Text controls are not automatically tokenized. Raw tensors bypass image decoding and implicit image normalization; explicitly declared preprocessing operations still run. Output type tensor returns shape and complete float32 data. Label, score and scalar outputs remain available.

Responses include outputs and measured preprocessing, inference, extraction and postprocessing times. Timing excludes response transmission and is not a performance guarantee.

Errors use the shape `{"error":{"code":"...","message":"..."}}`. A body that is not JSON, an application-manifest request with missing, unknown or mis-shaped inputs, and a request rejected by the batching shape check return 400 with code `invalid_input` and a message describing what is wrong. Other failures, including typed-recipe input validation inside the runner, return 422 with a generic message; the detailed cause is written to the server log under the request id.

`/v1/stream` returns HTTP 200 as soon as the stream starts. A failure after that point arrives as an SSE `error` event, and a stream that ends without a `done` event is incomplete. The server log records such a failure as `prediction_failed` with `status` 422, which is the failure class rather than the HTTP status sent.

## Operations

**Request ids.** Every response carries an `x-request-id` header. A caller-supplied `x-request-id` of up to 128 characters from `[A-Za-z0-9-_.:]` is reused, so a gateway trace id flows through; otherwise the server generates one. Log lines for a failed request include the same id.

**Logs.** The server writes JSON lines to stderr: startup (`ready`), every failed prediction (`prediction_failed`, with status, request id and error chain), worker panics (`worker_panicked`), `draining` and `stopped`. Pass `--access-log` to also log one line per request with route, status and latency.

**Health.** The listener binds only after every worker has loaded, so probes get connection refused while the server starts; use a startup probe with a generous failure threshold for large models. `/health/ready` returns 503 while draining after a shutdown signal, and after an unrecoverable worker failure. `/health/live` returns 503 only after an unrecoverable worker failure (for example a panicked inference worker), so a liveness probe restarts the process instead of leaving a replica permanently unready.

**Graceful shutdown.** On SIGTERM or SIGINT the server marks itself not ready, keeps serving for `--shutdown-delay-ms` (default 0, at most 120000) so the orchestrator can stop routing to it, then stops accepting connections and waits for in-flight requests to finish before exiting with status 0. There is no forced deadline inside the process: a stuck native inference call keeps the process alive until the orchestrator's grace period ends and it sends SIGKILL. On Kubernetes set a delay of a few seconds and a `terminationGracePeriodSeconds` larger than the delay plus your longest request. The server handles signals itself, so it can run directly as PID 1 in a container.

**Metrics.** `/metrics` serves Prometheus text format and requires the same bearer token (`authorization.credentials_file` in a Prometheus scrape config). It exposes `ipxml_requests_total{route,status}`, the `ipxml_request_duration_seconds{route}` histogram for `/v1/predict` and `/v1/stream` (time to response headers), `ipxml_requests_in_flight` (until response headers), `ipxml_streams_active` (open stream bodies), `ipxml_workers`, `ipxml_workers_available`, `ipxml_ready`, `ipxml_draining` and `ipxml_uptime_seconds`. Unknown paths are counted under `route="other"`. `ipxml_workers_available` reports 0 after an unrecoverable worker failure. In continuous batching mode the decoder runs on a dedicated thread outside the worker pool, so `ipxml_workers_available` does not reflect decoder load there; use the request rate and latency series instead.

## Capacity and scaling

Set --workers to the number of independent warm pipelines and --threads to intra-operation threads per session. Each worker can hold a separate model copy: choose worker count from measured RAM and throughput. Requests unable to obtain a worker immediately return HTTP 503 with Retry-After rather than building an unbounded inference queue. With `--batch-size` above 1, each formed batch runs on its own worker, so up to `--workers` batches execute concurrently while the next batch fills; the batch queue is bounded and returns 503 when full. Request bodies and tensor sizes are bounded. The host must also enforce ingress limits, total memory, CPU, timeouts and network access.

Build a deployment image or mount a trusted bundle into a generic runner image. Start replicas on demand, route only after readiness succeeds, and scale or terminate replicas through your orchestrator. IPXml does not itself provision infrastructure or autoscale.

## Deployment responsibilities

IPXml provides a single-deployment inference process. Configure authentication at the gateway, network and filesystem isolation, request limits, resource quotas, replica lifecycle and scaling in your deployment environment. Use a separate process or stronger isolation boundary for each trust domain.

The legacy application manifest path uses float32 tensors. For native typed tensors, tokenizer integration, generation, streaming, accelerator configuration and batching, use [typed inference recipes](recipes.md). The repository includes a CPU Dockerfile and an example Kubernetes configuration. Accelerator compilation does not guarantee physical GPU compatibility.

## Direct repository deployments and external weights

The server can load model graphs from a staged repository without compiling a bundle. This avoids reading a large graph into an intermediate Rust byte buffer, bypasses the portable bundle's size limits, and preserves the graph directory required to resolve ONNX external weights. The file-backed path does not guarantee that the backend can fit a model in RAM or VRAM.

```sh
ipxml-serve --manifest app.ipxml --artifact-root /models/staged-snapshot
```

The artifact root must be an immutable, materialized snapshot of a trusted repository. Hugging Face's cache often uses symlinks pointing outside the snapshot; materialize/copy the files into the isolated artifact root rather than handing the runner a symlink cache. Resolve and pin revisions before staging. This command does not download from Hugging Face or execute repository Python.

External-data resolution is delegated to ONNX Runtime. Model files may reference other files; isolate each deployment filesystem before loading untrusted artifacts. The manifest path check alone is not a sandbox for native model execution.

## Declarative adapter composition

Each model input binding can source a request input, an earlier model output or a constant tensor. Input-level transforms run first, followed by per-binding transforms; the final tensor must match the graph input. Output transforms run before serialization. For example:

```yaml
models:
  - id: encoder
    path: encoder/model.onnx
    inputs:
      - name: features
        source: workload
  - id: head
    path: head/model.onnx
    inputs:
      - name: weighted
        source: encoder:weighted
        preprocess:
          - op: scale
            factor: 0.5
      - name: bias
        constant:
          shape: [1]
          data: [5.0]
```

See the repository's examples/partitioned fixture for the complete manifest and external-weight test. HTTP image inputs can be provided as a JSON object with a base64 field; they are decoded in memory and passed through the declared preprocessing. The API does not accept client filesystem paths.

New tensor operations include sigmoid, relu, tanh, exp, log, abs, sqrt, pow, l2_normalize, slice, gather and channel_normalize. For channel normalization specify the axis explicitly (1 for NCHW, 3 for NHWC) together with mean, std and optional scale. Use this instead of guessing the channel axis.

The typed recipe format supports native tokenization, typed integer/half tensors, bounded generation, named multi-input tensor operations and explicit backend configuration. The application manifest format has a more limited operation set. A repository with a custom Python-only model or unsupported operator cannot be made compatible merely by naming it in YAML.

The example Kubernetes NetworkPolicy permits ingress from pods labeled `app: ipxml-gateway` in the namespace `ipxml-gateway`. Replace both selectors with the actual gateway namespace and pod labels before applying the example. Other ingress is denied by default.

## Precompiled CPU distribution

The headless distribution workflow builds a Linux x86-64 Debian trixie
compatible archive (not Debian Bookworm; requires system libssl3t64, libstdc++6 and ca-certificates) with the native server, recipe CLI, ONNX runtime libraries
and an offline REPY compiler wheelhouse. It smoke-tests the packaged binaries
and compiler before publication. Release publication runs on main when the packaging workflow changes,
or through an explicit main-branch workflow dispatch; releases are named after the source commit. Verify the
archive digest against a trusted release record before installation. The
archive contains no infrastructure-specific credentials or provisioning code. The bundled launchers resolve native libraries relative to their installation directory. REPY wheels target CPython 3.13 on Linux x86-64.
