---
id: faq
title: FAQ
---

## Does IPXml infer inputs automatically?
Basic controls can be inferred from some ONNX model signatures when inputs or outputs are omitted. Explicit bindings and tensor shapes are recommended; inferred controls are not guaranteed to match every model.

## Can I use custom labels?
Yes. Provide `labels.inline` or `labels.path`.

## Is GPU supported?

The application manifest path uses CPU tensor operations. Typed recipes support explicit CUDA and TensorRT execution provider configuration in compatible builds; physical GPU validation is incomplete. See [typed inference recipes](recipes.md).

## Can I embed this UI?
The native UI backend is based on egui. A stable third-party embedding SDK is not part of the preview.

## I still use `ipxml-cc` / `ipxml-runtime`. Is that okay?
`ipxml-cc cc` remains a compatibility command. Prefer the unified `ipxml` executable for all new workflows.
