# Security and support boundaries

IPXml is a developer preview for **trusted local applications**. ONNX models and manifests are executable inputs to complex native libraries and expression engines. A bundle is not a sandbox. Only compile or execute models and manifests you trust; run unknown artifacts in an independently isolated environment instead.

- Browser mode listens on IPv4 loopback only, checks Host and Origin headers, rejects client-supplied server file paths, limits form bodies to 8 MiB, and removes uploaded files after the request. It is not authenticated; do not expose it through a reverse proxy or tunnel.
- Compilation rejects absolute/traversal asset paths and paths that resolve outside the project. It refuses to overwrite an existing destination. Bundle reading checks ambiguous names and enforces per-entry limits (1 MiB manifest, 512 MiB model, 16 MiB asset).
- These checks do not prevent all resource-exhaustion attacks or sandbox ONNX execution. There is no overall per-process memory quota, hostile-model isolation, or cryptographic signature validation. The local browser UI is not a public API.
- Browser media outputs are currently available in the desktop runtime only. Temporary files are cleaned up on normal request completion, not necessarily after abrupt process termination.
- Inputs and models are processed locally during inference; build tooling may download dependencies. No privacy or compliance certification is implied.

For a potential vulnerability, use GitHub's private vulnerability reporting if enabled for this repository, or contact the maintainer privately. Do not publish exploit details or real customer data in public issues.

The headless server additionally supports direct file-backed manifests. Use materialized immutable snapshots in a separately isolated filesystem: ONNX external weight references are interpreted by the native backend. Do not mount host secrets or other tenants' data. File-backed mode intentionally does not impose the ZIP model byte limit; enforce deployment storage, RAM/VRAM and execution quotas outside the process. The authenticated server is intended for a private gateway, not direct public exposure.
