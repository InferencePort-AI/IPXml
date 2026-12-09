---
id: roadmap
title: Compatibility and development status
---

This page records implemented capabilities and remaining technical limitations. It is not a release schedule.

## Validated paths

- CPU typed recipe execution, cached decoding, parallel graphs, microbatching and experimental CPU continuous decoding on synthetic fixtures.
- Pinned MiniLM embeddings compared with a Python ONNX Runtime reference, including REPY-generated recipes.
- Restricted non-root CPU container smoke test.
- CUDA/TensorRT feature compilation.

These checks do not establish universal model compatibility or a GPU performance advantage.

## Current limitations

| Area | Limitation |
| --- | --- |
| Model formats | Compatible ONNX graphs only; external weights must be staged with their graphs. |
| Processors | Selected image, audio and tokenizer configurations; not arbitrary Hugging Face Python processors. |
| Generation | Explicit cache mappings and bounded loops; no GPU paged KV-cache scheduler. |
| Continuous decoding | Experimental CPU gather/scatter; shape-compatible groups and final-token responses only. |
| Hardware | Physical GPU parity and performance testing remain incomplete. |
| Memory | Interpreter limits do not bound all native allocations; use host resource enforcement. |
| Isolation | No native graph sandbox or built-in multitenant service. |
| Artifact locks | Declared files only; immutable roots and trusted lock delivery are required. |

Broader reference parity, device-resident allocation reuse, processor coverage and GPU scheduling are areas of ongoing development. Consult the recipe and deployment reference for currently supported options.
