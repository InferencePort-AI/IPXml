---
id: faq
title: FAQ
---

## Does IPXml infer inputs automatically?
Basic controls can be inferred from some ONNX model signatures when inputs or outputs are omitted. Explicit bindings and tensor shapes are recommended; inferred controls are not guaranteed to match every model.

## Can I use custom labels?
Yes. Provide `labels.inline` or `labels.path`.

## Is GPU supported?
The preview uses ONNX Runtime with CPU tensor operations. GPU execution is not guaranteed.

## Can I embed this UI?
The native UI backend is based on egui. A stable third-party embedding SDK is not part of the preview.

## I still use `ipxml-cc` / `ipxml-runtime`. Is that okay?
`ipxml-cc cc` remains a compatibility command. Prefer the unified `ipxml` executable for all new workflows.
