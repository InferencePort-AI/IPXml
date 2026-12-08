---
id: bundles
title: Bundles
---

A bundle is a single file with the `.ipxmodel.import` extension. It contains:

- one or more model files (`*.onnx`)
- `app.ipxml`
- referenced assets (such as label files)

## Create a Bundle

```bash
ipxml cc --ipxml examples/mnist/app.ipxml --out mnist.ipxmodel.import
```

## Bundle Assets

If your schema references `labels.path`, the bundler will include it automatically.

```yaml
labels:
  path: labels.txt
```

## Limits and portability

Bundle entries are ZIP files read by name, not extracted. Paths must be project-relative and cannot traverse outside the project, including via symlinks. The compiler refuses existing output files. Entry limits are 1 MiB for the manifest, 512 MiB per model and 16 MiB per asset. A bundle is not a sandbox or a signed package; use trusted artifacts only.
