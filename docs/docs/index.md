---
id: index
title: IPXml documentation
slug: /
sidebar_position: 0
---

IPXml is a standalone declarative inference language and native Rust runtime for compatible ONNX models. A recipe defines preprocessing, graph invocations, intermediate tensors, control flow and postprocessing without requiring a Python inference script.

There are two authoring formats:

- **Typed recipes:** YAML with `recipe_version: 1`, or REPY compiled to the same recipe format. Use these for typed tensor pipelines and headless inference.
- **Application manifests:** YAML-based `.ipxml` files for portable bundles, local interfaces and simpler model pipelines.

## Reference

| Topic | Description |
| --- | --- |
| [Getting started](getting-started.md) | Build the tools and run a deterministic example. |
| [Typed inference recipes](recipes.md) | Inputs, operations, graph bindings, control flow and artifact staging. |
| [REPY compiler plugin](repy.md) | Optional source-language frontend. |
| [Inference server](deployment.md) | Run a persistent HTTP service on your own infrastructure. |
| [Schema reference](schema.md) | Application manifests and layout definitions. |
| [CLI reference](cli.md) | Validate, compile, inspect and run applications. |
| [Runtime capabilities](product.md) | Supported execution paths and limitations. |

IPXml is a developer preview. Model compatibility depends on exported graph signatures, operators, preprocessing and the installed execution provider.
