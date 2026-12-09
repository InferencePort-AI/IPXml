# REPY inference plugin

The separately installable `ipxml-repy` compiler plugin translates a restricted REPY program into the same typed recipe used by the Rust inference engine. JSON is emitted as a YAML-compatible recipe, without a Python runtime dependency at inference time. The plugin is a build-time authoring tool, not a Python execution environment.

## Install from source (preview)

Install the REPY compiler SDK from its reviewed plugin API branch/commit, then install this package:

```sh
python -m pip install -e /path/to/restructuredpython
python -m pip install -e plugins/repy
repy examples/recipes/minilm.repy --plugin ipxml --target ipxml -o model.recipe.yaml
ipxml-recipe stage --recipe model.recipe.yaml --artifact-root ./snapshot
ipxml-recipe check --recipe model.recipe.yaml --artifact-root ./snapshot
```

The SDK must contain `restructuredpython.plugins` API v1; the existing 2.6.0 release alone may not contain it yet. The preview has not been published. Use a pinned reviewed SDK checkout. Existing YAML recipes remain fully supported.

## Example

```python
encoder = onnx("onnx/model.onnx")
tok = tokenizer_file("tokenizer.json")

@inference
def predict(text: str) {
    tokens = tok.encode(text, max_length=256)
    hidden = encoder(input_ids=tokens.ids, attention_mask=tokens.mask,
                     token_type_ids=tokens.types).last_hidden_state
    return {"embedding": hidden |> masked_mean(?, tokens.mask) |> l2_normalize(?, axis=-1)}
}
```

## Supported subset

Model/tokenizer declarations, pinned repository metadata, typed parameters, named outputs, graph calls, multi-output `infer`, explicit `bound_infer`, tokenizer encode/decode, native preprocessing/postprocessing, scalar transforms, tensor arithmetic, literal-bounded `for i in range(N)`, integer-equality branches, and advanced `native` instructions. Use `Tensor[float32, 1, 0]` for a rank-two input with a dynamic second axis. Shared symbolic dimensions, arbitrary functions, imports, dynamic Python, arbitrary templates and general grammar extensions are not supported. All calls are statically recognized and unsupported constructs fail. `options(advanced=True)` enables low-level operations and control flow. `native("generate", model="decoder", initial_token=first, ...)` accepts explicit recipe fields; known variable references become slot names and literal strings stay strings. The Rust validator is authoritative; REPY `--check` checks lowering only, not actual graph types or resources.

The SDK does not import or run customer source. Installed plugins themselves are trusted executable code; pin and review them, restrict the build environment, and validate/lock staged model artifacts before running isolated workers. No auto-installation or customer-provided plugin discovery is permitted for managed builds.

### Low-level execution

Use `parallel(left=a(x=x).y, right=b(x=x).y)` to explicitly schedule distinct graph sessions together. The result exposes `left` and `right`. Use `concat([a, b], axis=0)`, named tensor operations, `emit(value, name="progress")`, and `drop(variable)` for explicit state management. CPU arithmetic is float32; use `int_binary` for exact integer arithmetic. The advanced option is required for those operations. A bounded loop may rebind named tensor slots but may not rebind records. Automatic state reclamation currently requires straight-line pipelines. See the parallel example for a complete native graph program.

Compiler output is limited to the native recipe reader's 1 MiB budget. Built-in intrinsic names are reserved to prevent ambiguous bindings.
