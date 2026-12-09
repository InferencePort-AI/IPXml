---
id: product
title: Runtime capabilities
---

## Execution formats

| Format | Execution tools | Intended use |
| --- | --- | --- |
| Typed recipe (`recipe_version: 1`) | `ipxml-recipe`, `ipxml-serve --recipe` | Explicitly typed inference, model composition and native preprocessing/postprocessing. |
| Application manifest (`.ipxml`) | `ipxml`, `ipxml-cc`, `ipxml-serve --manifest` | Application input/output definitions, layout and simpler graph pipelines. |
| Portable application bundle | `ipxml run`, `ipxml predict`, `ipxml-serve --bundle` | Distributing a manifest, small model files and assets together. |
| REPY source | `repy --plugin ipxml --target ipxml` | Compiling a restricted source program into a typed recipe. |

The REPY frontend requires Python during compilation. The Rust inference runtime does not require Python.

## Typed recipe capabilities

- Dense numeric tensors, native tokenization and decoding, image and WAV processing, pooling and normalization.
- Named graph inputs and outputs, independent parallel graph invocations, bounded control flow, cached generation, and explicit CPU/device output placement.
- Optional static type checks, definite-assignment checks, state limits and straight-line last-use reclamation.
- Revision-pinned public Hugging Face artifact staging and SHA-256 locks for declared deployment files.
- Persistent HTTP prediction, optional streaming, stateless microbatching and experimental shape-compatible CPU continuous decoding.

See [Typed inference recipes](recipes.md) for syntax, execution options and restrictions.

## Compatibility and limits

CPU execution and a pinned MiniLM embedding recipe have reference tests. CUDA and TensorRT configurations have compile checks; these are not hardware performance or compatibility guarantees. Model-specific operators, unsupported graph formats, arbitrary Python preprocessing, general chat templates and arbitrary processor configurations are not automatically supported.

IPXml does not provision machines or manage a fleet. Run it locally or deploy the server with your own orchestrator. Native model execution is not sandboxed by recipe validation or content locks. Use trusted artifacts and appropriate process, filesystem, network and resource isolation.

See [Inference server](deployment.md) for deployment requirements and [Compatibility and development status](roadmap.md) for current limitations.
