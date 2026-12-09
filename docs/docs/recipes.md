---
id: recipes
title: Typed inference recipes
---

The opt-in recipe_version: 1 format runs named, typed values through an explicit sequence of native operations. Existing app.ipxml manifests continue to work unchanged. Start with simple input, model, infer and output mappings; advanced: true enables loops, branches and low-level controls.

## Run

```sh
cargo build --locked --release -p ipxml-engine --features server --bins
ipxml-recipe check --recipe recipe.yaml --artifact-root /models/snapshot
ipxml-recipe predict --recipe recipe.yaml --artifact-root /models/snapshot --input input.json
ipxml-serve --recipe recipe.yaml --artifact-root /models/snapshot --threads 4
```

The authenticated server accepts the same JSON object as the CLI. The host injects IPXML_API_KEY. Each request receives fresh state, and each worker has its own warm sessions.

## Minimal recipe

```yaml
name: identity
recipe_version: 1
models:
  encoder: {path: model.onnx}
inputs:
  tokens: {type: int64, shape: [1, 3]}
pipeline:
  - op: infer
    model: encoder
    inputs: {input_ids: tokens}
    outputs: {last_hidden_state: embedding}
outputs: {embedding: embedding}
```

Graph input/output names must match the real ONNX signature. For dynamic dimensions, declare 0 in the input shape and provide an explicit JSON tensor object with concrete shape and data. Numeric tensor types include float32, float64, float16, bfloat16, int64, int32, int8, uint8 and bool. String values are request-local text, not native ONNX string tensors. ONNX outputs passed directly into another graph remain native ORT values; transforms and final serialization may copy them to CPU.

## Operations

- infer: named graph input and output mapping. Values can be overwritten to carry request-local recurrent state.
- constant, copy: construct and duplicate typed values.
- tokenize, decode: uses the native Hugging Face Rust tokenizer library for supported tokenizer.json configurations (including BPE, WordPiece and Unigram), with paired text, special tokens, masks, token type IDs, explicit truncation and optional fixed-length padding. This is not Transformers processor/chat-template compatibility.
- transform: supported native float32 operations; scripting, resize/crop and matrix multiplication are excluded from this recipe format for now.
- masked_mean: attention-mask mean pooling over [batch, tokens, hidden] with int64 binary mask.
- advanced only: cast, reshape, concat (float32/int64), drop, sample, repeat, if. Sample selects from the final vocabulary lane; temperature 0 is greedy. Sampling uses request-local RNG; CLI supports a seed. Repeat is bounded, with optional equality stop condition on one int64 value.

## Advanced session controls

```yaml
advanced: true
models:
  encoder:
    path: encoder.onnx
    execution:
      intra_threads: 4
      inter_threads: 2
      parallel: true
      deterministic: true
      memory_pattern: false
      optimization: extended
      intra_spinning: false
      inter_spinning: false
      dimensions: {batch: 1}
limits:
  steps: 1024
  timeout_ms: 30000
  state_bytes: 134217728
```

The host --threads ceiling bounds per-session threads. Defaults preserve ONNX Runtime optimization behavior. Overrides can increase memory, decrease performance or alter numerical results; benchmark each recipe. Arbitrary session config strings and native libraries are not exposed to customer YAML. Step/time/state ceilings are interpreter limits, not hard native execution cancellation or total process memory limits.

## Artifacts

Optional repository metadata records a Hugging Face org/name, immutable 40-character revision, and explicit files list. The runner verifies local files exist under the staged root; the separate stage command supports public repositories. Include external weight sidecars in the list. Use a dedicated read-only artifact root and isolated container.

## Examples

The examples/recipes directory contains a typed recurrent graph, tokenizer pipeline and half-precision graph. These are generated deterministic test fixtures, not benchmarks or compatibility claims for arbitrary HF models.

## Host-side artifact staging

```sh
ipxml-recipe stage --recipe recipe.yaml --artifact-root /models/new-snapshot --max-bytes 21474836480
```

The host command downloads only declared public Hugging Face files at the pinned revision, streams to disk with a total byte ceiling, and never overwrites an existing directory. Optional repository.sha256 entries verify individual files at staging and loading. For example:

```yaml
repository:
  id: organization/model
  revision: 0123456789abcdef0123456789abcdef01234567
  files: [onnx/model.onnx, onnx/model.onnx_data, tokenizer.json]
  sha256: {}
```

Use real revision and digest values. Pinning alone is not independent integrity verification. Stage outside the inference worker in a restricted egress environment; private/gated downloads are not implemented. Run the result read-only inside a tenant-isolated container. HTTPS redirects are supported for artifact CDNs; the host must enforce network egress policy.

## Advanced tensor primitives

- alias/copy: bind another variable to the same immutable native ONNX value without a host transfer; drop removes a reference. Memory accounting is intentionally conservative and counts aliases separately.
- fill: construct float32/int64/int32/bool constants without a JSON array.
- shape_of: emit native int64 shape dimensions.
- slice: select axis ranges for float32/int64/float16/bfloat16.
- binary: explicitly named float32 broadcast arithmetic (add/sub/mul/div/min/max).

## Optional accelerator controls

Build a runtime with the cuda or tensorrt Cargo feature only on compatible infrastructure. In advanced mode, execution.provider can be cpu, cuda, or tensorrt; device_id selects a visible device. TensorRT registers CUDA as a fallback provider. Set cpu_fallback: false to disallow CPU graph fallback. Unsupported builds or failed provider registration produce errors, not a silent CPU switch. GPU runtime libraries and physical hardware still need validation on the deployment host.

## Media processing and detection

Declare an input as type: bytes and supply a base64 string or an object containing base64. The image_decode step converts bounded images to float32 NCHW/NHWC RGB or grayscale arrays with explicit dimensions and resize filter; pixel values are 0–255, so scaling and normalization are explicit downstream transforms. The audio_decode step reads PCM/float WAV, mixes channels to mono and optionally performs linear resampling, producing [1,samples]. This is a waveform adapter, not a Mel/STFT processor. NMS consumes float32 XYXY boxes [N,4] and scores [N] and returns exact int64 selected row indices; it is single-class and deterministic.

Recipe timeout now requests cooperative ONNX Runtime termination via RunOptions when the deadline expires. This is not a hard kernel/OS deadline. The orchestrator still needs a kill/restart policy and resource isolation.

## Streaming and benchmarking

An advanced recipe can emit a named intermediate value using op: emit, source and name. The authenticated POST /v1/stream endpoint returns server-sent events: output (name/value), then done (final outputs/timing) or error. A stream that closes without done is incomplete. Events are bounded and clients that cannot consume them fail rather than holding an unlimited queue. Disconnect requests cooperative graph cancellation. The same recipe works with /v1/predict, which returns only final outputs.

```sh
ipxml-recipe benchmark --recipe recipe.yaml --artifact-root /models/snapshot --input input.json --warmup 3 --iterations 30
```

Benchmark reports measured startup, mean, p50/p95/p99 latency and serial warm throughput. It excludes HTTP transport and is not a GPU or concurrent load benchmark. Use release builds and target deployment hardware for performance comparisons.

## Planning and automatic batching

Startup validates that every referenced value is defined on all paths. For straight-line recipes, set reclaim_unused: true to reclaim variables after their last use. Aliases share immutable native values and are counted once in state accounting. The host can raise --max-state-bytes for large native caches (default 256 MiB, up to 8 GiB on 64-bit builds); CPU transformations and JSON exports retain smaller bounds. These limits are not total process RSS or GPU memory caps.

Set batchable: true on a single stateless graph recipe with input shapes [0, fixed...] and dynamic axis-zero graph inputs/outputs. The model author must guarantee independent examples; the runtime does not infer that property. Start ipxml-serve with --batch-size 8 --batch-wait-ms 3. It groups bounded queued single-example requests, runs a combined graph invocation and splits outputs along axis zero. This is microbatching, not continuous LLM batching. Queue saturation returns 503. Requests containing invalid numeric values may fail their whole group.

The generate operation handles a single sequence with declared decoder token/logit names, cache initial slots and present-output mappings, optional int64 attention-mask growth and position IDs, greedy or stochastic sampling, EOS and bounded token count. Prefill and model-specific initial cache shapes are expressed in preceding YAML steps. It does not infer unknown model cache layouts.

## Native audio and diffusion operations

The speech path exposes stft (periodic Hann, radix-2 FFT, power spectrum, optional reflect centering), mel (HTK or Slaney scale; Slaney area normalization), and log_mel (log10 floor, optional dynamic range and Whisper-style affine scaling). Frame orientation is [frequency, time]. FFT sizes with prime factors at most 31 are supported (including common 400-point speech windows); pad_or_trim can set a waveform or spectrum length explicitly. These are primitives, not a claim of model parity.

Diffusion recipes can build seeded normal noise, classifier-free guidance, and deterministic DDIM eta=0 steps with explicit cumulative alpha values and epsilon/sample/v_prediction modes. Other scheduler families and full diffusion workflows are not yet built in.

Messages inputs accept a bounded array of system/user/assistant role and content objects. format_chat supports explicit ChatML and Llama 3 conventions, not arbitrary tokenizer_config.json Jinja templates. Set tokenization special_tokens appropriately to avoid duplicate delimiters.

Advanced opt-in fuse_elementwise: true combines adjacent supported scalar operations into one in-place CPU traversal, preserving per-element operation order. It is not ONNX graph fusion or GPU kernel fusion. The reshape primitive now uses typed CPU buffers instead of JSON. Greedy sampling scans logits once; top-k sampling uses partial selection. All gains require workload-specific benchmarks.

## Compatibility and isolated deployment

The repository includes a pinned sentence-transformers/all-MiniLM-L6-v2 ONNX recipe and a manual Real-model parity workflow comparing tokenizer, graph, pooling and normalization with Python ONNX Runtime. Python is used only for testing. The initial CPU reference workflow passed against the pinned MiniLM model. This does not establish parity for other model families.

The deploy/Dockerfile builds a non-root CPU runtime. The example Kubernetes deployment provides a read-only model mount/root filesystem, resource limits, startup/readiness/liveness probes, no service-account token, restricted security context and default-deny egress policy. Replace placeholder image, PVC, secret and gateway labels in your own isolated deployment namespace. A standard container is not a sufficient isolation boundary for arbitrary untrusted native model execution; use a dedicated sandbox or microVM and a trusted artifact validation process. The image smoke and accelerator compile workflows support manual triggers and scoped preview-branch changes. CUDA/TensorRT feature compilation passed; physical GPU tests remain separate.

The image_processor step reads a staged Hugging Face preprocessor_config.json at startup. Supported families are ViT, CLIP and DeiT RGB processing with explicit size/shortest-edge resize, optional center crop, interpolation selection, rescale and channel normalization. It emits [1,3,height,width]. Unsupported padding or other processor types fail explicitly. PIL-level interpolation parity still needs real-model reference tests.

### Explicit native device placement

Advanced bound_infer invokes the graph through ONNX Runtime I/O binding. Each named output declares a slot and device (cpu or cuda, optional device_id). CUDA placement requires a matching CUDA/TensorRT graph and CUDA build. GPU-resident outputs may feed another graph without IPXml serializing them. Host tensor operations and JSON export explicitly reject device-only slots; bind a downstream graph output to CPU before using them. This gives advanced users a path to device-local transformations by supplying their own ONNX helper graphs. It does not implement arbitrary GPU tensor kernels or guarantee zero-copy between incompatible providers. Each invocation uses a fresh binding to avoid overwriting prior native outputs. Physical CUDA parity, transfer accounting and reusable buffer pools still need validation.

### Experimental continuous decoder batching

For a CPU recipe explicitly declaring advanced: true and continuous_batchable: true, a single generate operation with request-provided initial tokens and cache tensors can use --continuous-batch-size 4 with one worker. All graph inputs/outputs must have dynamic batch axis zero. The scheduler admits new requests between token steps, groups identical tensor signatures, combines cache rows, executes one graph per compatible group, scatters present cache rows and removes completed/cancelled requests. Each sequence has independent RNG, EOS, state and deadline. --continuous-state-bytes bounds aggregate retained state (default 256 MiB); the existing body queue also has a byte cap.

This preview uses bounded CPU gather/scatter rather than paged GPU KV caches; incompatible shapes are scheduled in separate groups. The API returns final tokens through /v1/predict, not SSE in continuous mode. Prefill, variable-length padding, per-sequence sampling overrides, GPU scheduling and real LLM throughput comparisons remain future work. An error or deadline in a shared graph invocation can fail that group. Do not enable this mode without model-specific parity and load tests.

## Generate a recipe from a graph

For a trusted staged artifact, scaffold inspects the actual graph signature, including tensor types and dynamic dimensions, and writes an editable YAML file without overwriting existing files.

```sh
ipxml-recipe scaffold --artifact-root ./snapshot --model onnx/model.onnx --output recipe.yaml
ipxml-recipe check --recipe recipe.yaml --artifact-root ./snapshot
```

The raw profile uses input_0, input_1, etc. as request keys and preserves ONNX output names. For compatible text encoders, specify --profile embedding --tokenizer tokenizer.json --max-length 256. This explicitly selects attention-mask mean pooling and L2 normalization; it is not appropriate for every embedding model. Unknown graph signatures fail rather than guessing preprocessing. Review generated recipes and use parity tests before deployment.

## Prompt-to-text and native outputs

For a prefill/decoder pair, tokenize the prompt, invoke the prefill graph with its full sequence, bind present-cache outputs, and sample the first token from prefill logits. sequence_meta derives the next attention mask and position from one unpadded prompt. Set generate.include_initial: true so the prefill token is included in the total token budget and an initial EOS immediately stops generation. The decoder consumes that token and hands off native cache values on every iteration. Decode the resulting token tensor with the configured tokenizer. Float16 and bfloat16 logits are supported in single-sequence generation and sampling.

classify returns ranked JSON objects with ID, optional label and score; softmax is opt-in. image_encode returns PNG base64 and dimensions from an explicit NCHW or NHWC RGB/grayscale tensor with a declared numeric range. audio_encode returns mono PCM16 WAV base64 from a waveform. No output filesystem paths are accepted. Media output is bounded and returned directly in the JSON outputs object.

## Static typing

Scaffolded recipes enable strict_types: true by default. Existing recipes can opt in. At startup the compiler checks statically known graph input dtypes, compatible fixed dimensions, host/device placement, numeric operation inputs, decoder cache dtypes and exportable outputs. Unknown dimensions and control-flow merges are conservatively treated as unknown; runtime validation still applies. This is not proof of numerical correctness or resource safety.

## Dynamic tensor programs

Advanced recipes support int_binary (checked exact int64 broadcasting), compare (int64 0/1 tensor), range (scalar int64 start/stop, signed step, exclusive stop), gather (runtime int64 indices, axis, negative indices), reshape_from and fill_from (shape provided by an int64 vector), and bounded rank-two float32 matmul. Repeat may declare index to expose its zero-based int64 iteration counter. ddim_from consumes float32 alpha and previous_alpha slots, enabling a schedule tensor to be indexed inside a loop without generating repeated YAML operations. These CPU operations have element/work ceilings; they are not arbitrary GPU kernels.

## Verified deployment snapshots

Create a content lock for a trusted staged recipe:

```sh
ipxml-recipe lock --recipe recipe.yaml --artifact-root ./snapshot --output artifact-lock.json
ipxml-recipe verify --recipe recipe.yaml --artifact-root ./snapshot --lock artifact-lock.json
ipxml-serve --recipe recipe.yaml --artifact-root ./snapshot --artifact-lock artifact-lock.json
```

The lock includes the recipe digest, graph files, declared repository files and referenced tokenizer/processor configs. For local graphs with external data, explicitly include each sidecar using repeated --file arguments. Locks are not signed; distribute the trusted lock or its fingerprint through the deployment control plane. The server verifies before loading and reports the fingerprint via authenticated metadata. Artifacts must stay immutable between verification and execution. A lock is not an ONNX validator or sandbox and does not discover arbitrary external references; native model execution still requires tenant isolation.

## REPY authoring frontend

See [REPY inference plugin](./repy.md) for the optional syntax-based compiler frontend. YAML remains the runtime interchange format.
