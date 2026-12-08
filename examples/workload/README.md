# Support workload estimator

A deterministic demonstration of the complete IPXml workflow. The checked-in ONNX graph uses a synthetic linear equation, not a trained production model:

```
minutes = 5 + 0.5 * open_tickets + 2 * priority_tickets + handoffs
```

The example input produces 17 minutes. A second input of [20, 4, 6] produces 29 minutes. These coefficients are illustrative; do not use the example for operational staffing decisions.

From the repository root, with Rust installed:

```sh
cargo build --locked --bin ipxml
target/debug/ipxml check --ipxml examples/workload/app.ipxml
target/debug/ipxml cc --ipxml examples/workload/app.ipxml --out workload.ipxmodel.import
target/debug/ipxml inspect workload.ipxmodel.import
target/debug/ipxml predict workload.ipxmodel.import --input examples/workload/input.json
target/debug/ipxml run workload.ipxmodel.import --serve --port 7860
```

Open http://127.0.0.1:7860, run the default inputs, then change the ticket counts and rerun. Use a new output filename on subsequent compilations, or remove the old bundle deliberately. On Windows use `target\debug\ipxml.exe`.

The small ONNX file is generated from `generate_model.py`. The generator uses only the Python standard library. No model downloads, credentials or network inference calls are required after installation.
