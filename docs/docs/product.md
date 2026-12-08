---
id: product
title: Product and pilot
---

# From model artifact to application

## The problem

A trained model is not a deliverable. A researcher or ML engineer still has to write input conversion, inference glue, a usable interface, and a distribution mechanism. Every recipient needs the same model, preprocessing and environment; a notebook alone is rarely enough.

IPXml packages those application-level decisions with the model instead of asking developers to implement them separately for every demo or internal tool.

## First customer

Applied ML teams and research groups that already export numerical or vision models to ONNX and need a repeatable way for colleagues, evaluators or clients to try them. The first use case is a local, single-user application or model handoff, not a public inference service.

## What the developer preview contains

- YAML manifest, compiler and portable model bundle.
- Rust/ONNX Runtime execution with native and loopback browser interfaces.
- Numeric JSON predictions for automation and repeatable checks.
- Explicit input bindings, ordered pipelines and typed preprocessing/postprocessing.
- Graphical schema editor and source/bundle inspection.

Model/operator compatibility depends on ONNX Runtime and the runner's tensor and UI support. No production service, broad GPU support, arbitrary Python integration, model sandbox or hosted deployment is claimed.

## 90-second live demonstration

1. Open the workload example manifest; show the three named input fields and the ONNX input binding.
2. Run `ipxml check` followed by `ipxml cc` to produce a single bundle.
3. Use `ipxml predict workload.ipxmodel.import --input examples/workload/input.json`. The synthetic model should return an estimate of 17.
4. Start the browser interface using `ipxml run workload.ipxmodel.import --serve`. Run the default inputs and then set them to 20, 4, 6; the expected result is 29.
5. Explain that the numeric demo is deterministic and the same runtime can also execute compatible exported image models. Show the existing MNIST or Inception example only after verifying it on the demonstration machine.

## Differentiation

Python demo frameworks such as Gradio and Streamlit make building model interfaces straightforward and are suitable when custom Python logic is needed. ONNX Runtime provides the inference engine. IPXml's proposed niche is the combination of a declarative application contract, bundled model and assets, and multiple execution surfaces without authoring a separate application for each. That differentiation is a hypothesis to test, not a claim of universal superiority or uniqueness.

## Pitch

**IPXml turns exported AI models into portable, runnable applications.** A single declarative manifest describes the model, preprocessing, input controls and output presentation; the compiler bundles everything needed by the application into one artifact. Teams can run the same bundle locally with a desktop interface, browser interface, or command-line prediction. We are starting with compatible ONNX models and aiming to reduce the engineering work between model export and a usable demonstration or internal tool.

## Business and validation

Start with a free developer preview and a design-partner pilot. A potential future paid tier could add managed deployment, private artifact distribution, versioning and enterprise access controls, potentially integrated with InferencePort infrastructure. No pricing, adoption or revenue has been validated for IPXml.

Pilot with five ONNX model authors. Measure time from export to first successful prediction, manifest size, model compatibility, successful transfers to a second machine, and time spent debugging. Compare against each author's existing workflow. Record model/runtime versions and hardware; publish successes and failures together rather than inferring speed or adoption from a synthetic example.

Proposed release gates: green CI, repeatable Windows/macOS/Linux installation, verified example model licenses, compatibility matrix, threat model, and a documented upgrade path. Hosted serving additionally requires isolation, authentication, quotas, network controls, resource enforcement and a separate security review.
