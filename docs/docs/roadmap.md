---
id: roadmap
title: Roadmap
---

## Mission

Replace model-specific Python inference scripts with declarative, reusable YAML recipes. Serving is a consumer of the recipe engine, not the defining feature.

## Current preview

- Versioned typed recipe interpreter, native Hugging Face tokenizer integration, public revision-pinned artifact staging, recurrent state and advanced session controls (new work requires CI validation).

- File-backed ONNX repositories and external-data resolution, portable small-model bundles.
- Ordered model graphs with named inputs/outputs, per-binding transforms and literal tensors.
- Float32 tensor transforms, image decoding, output decoding and raw tensors.
- Persistent inference server with readiness, authentication, bounded workers and timing.

## Priority: recipe completeness

1. Extend native typed operators, add device-local transforms and validate large cache workloads.
2. Expand Hugging Face processor configuration and chat templates; verify tokenizer behavior against reference pipelines.
3. Named tensor expressions: combine inputs and intermediate tensors, broadcasting, concatenation, slicing, padding, pooling, reductions and model-specific decode operators.
4. Expand generation and continuous batching, model-specific KV cache handling, token streaming, diffusion schedulers and multimodal pipelines.
5. Artifact resolution: pin Hugging Face commit revisions, materialize only declared graphs/sidecars/tokenizers/configs into isolated immutable snapshots. No remote Python execution by default.
6. Backend/hardware selection: CPU, GPU execution providers, precision, graph optimizations, memory policies and large-model compatibility.

## Compatibility gates

Maintain executable recipes and golden output comparisons against the original reference pipeline. Cover vision classification/detection, text embeddings, encoder-decoder models, autoregressive models, diffusion and audio separately. A model family is supported only after validating representative graph signatures, preprocessing, output semantics and resource requirements. Not every Hugging Face repository contains ONNX or uses supported operators; report unsupported recipes clearly.

## Deployment gates

InferencePort owns artifact verification, network isolation, quotas, request cancellation, billing, autoscaling and replica lifecycle. Release only tested runtime builds; no public multi-tenant deployment until resource limits and isolation are independently verified.

## Next validation and optimization gates

The runtime now includes a compiled definite-assignment/last-use plan, independent graph parallelism, state limits, explicit cached generation, stateless dynamic microbatching, elementary CPU operation fusion, audio spectral processing, DDIM, named chat formats, and selected HF image processor configuration support. These are not a universal compiler or full generation scheduler. Remaining gates include production-scale GPU continuous batching with paged KV caches, reusable tensor pools, device-local kernels, physical GPU benchmarks, additional processor/template and scheduler families, broader real-model parity, and isolated fleet rollout. CPU shape-compatible continuous decoding and explicit I/O binding are implemented as preview paths. MiniLM reference parity and CUDA/TensorRT feature compilation passed; these are not GPU performance results.
