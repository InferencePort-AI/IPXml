"""Static lowering into the existing recipe format; no application execution.

All calls are recognized by AST structure, never resolved as Python objects.
The Rust compiler/runtime remains the authority for graph and tensor validity.
"""
from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass
from restructuredpython.plugins import Registry, Target

DTYPES = frozenset(("float32", "float64", "float16", "bfloat16", "int64",
                    "int32", "int8", "uint8", "bool", "string", "bytes", "messages"))
TYPES = {"str": "string", "bytes": "bytes", "Messages": "messages", "int": "int64",
         "float": "float32", **{x: x for x in DTYPES}}
ADVANCED = frozenset(("cast", "reshape", "concat", "binary", "int_binary", "compare",
    "range", "gather", "matmul", "reshape_from", "fill_from", "ddim_from",
    "sample", "fill", "shape_of", "slice", "alias"))
# (positional slot fields, required literal/structured fields, optional fields)
OPS = {
    "masked_mean": (("source", "mask"), (), ()),
    "cast": (("source",), ("dtype",), ()),
    "reshape": (("source",), ("shape",), ()),
    "shape_of": (("source",), (), ()),
    "slice": (("source",), ("axis", "start", "end"), ()),
    "binary": (("left", "right"), ("operator",), ()),
    "int_binary": (("left", "right"), ("operator",), ()),
    "compare": (("left", "right"), ("operator",), ()),
    "matmul": (("left", "right"), (), ()),
    "gather": (("source", "indices"), ("axis",), ()),
    "reshape_from": (("source", "shape"), (), ()),
    "fill_from": (("shape",), ("dtype", "value"), ()),
    "fill": ((), ("dtype", "shape", "value"), ()),
    "constant": ((), ("dtype", "value"), ("shape",)),
    "noise": ((), ("shape",), ()),
    "range_tensor": (("start", "stop"), ("step",), ()),
    "sample": (("source",), (), ("temperature", "top_k", "top_p")),
    "classify": (("source",), (), ("top_k", "softmax", "labels")),
    "image_decode": (("source",), ("width", "height"), ("layout", "color", "filter")),
    "image_processor": (("source",), ("config",), ()),
    "image_encode": (("source",), ("min", "max"), ("layout", "color")),
    "audio_decode": (("source",), (), ("sample_rate",)),
    "audio_encode": (("source",), ("sample_rate",), ()),
    "pad_or_trim": (("source",), ("axis", "length"), ("value",)),
    "stft": (("source",), ("fft_size", "hop"), ("center",)),
    "mel": (("source",), ("sample_rate", "fft_size", "bands"), ("min_hz", "max_hz", "slaney")),
    "log_mel": (("source",), (), ("floor", "dynamic_range", "whisper_scale")),
    "guidance": (("unconditioned", "conditioned"), ("scale",), ()),
    "ddim": (("sample", "prediction"), ("alpha", "previous_alpha"), ("prediction_type",)),
    "ddim_from": (("sample", "prediction", "alpha", "previous_alpha"), (), ("prediction_type",)),
    "format_chat": (("source",), ("format",), ("generation_prompt",)),
    "nms": (("boxes", "scores"), ("iou_threshold", "score_threshold", "max_output"), ()),
}
TRANSFORMS = {
    "l2_normalize": ((), ("axis", "epsilon")), "scale": (("factor",), ()),
    "softmax": ((), ("axis",)), "relu": ((), ()), "abs": ((), ()),
    "sigmoid": ((), ()), "tanh": ((), ()), "exp": ((), ()), "log": ((), ()),
    "sqrt": ((), ()), "pow": (("exponent",), ()), "clip": (("min", "max"), ()),
    "transpose": (("axes",), ()), "squeeze": ((), ("axes",)),
    "unsqueeze": (("axes",), ()), "arg_max": ((), ("axis",)),
    "top_k": (("k",), ("axis", "largest")),
    "mean": ((), ("axis", "keepdims")), "std": ((), ("axis", "keepdims")),
    "sum": ((), ("axis", "keepdims")),
    "normalize": ((), ("scale", "mean", "std")),
    "channel_normalize": (("axis", "mean", "std"), ("scale",)),
}
EXECUTION = frozenset(("provider", "device_id", "cpu_fallback", "intra_threads",
    "inter_threads", "parallel", "memory_pattern", "deterministic", "intra_spinning",
    "inter_spinning", "optimization", "dimensions"))
OPTIONS = frozenset(("advanced", "strict_types", "reclaim_unused", "batchable",
                    "continuous_batchable", "fuse_elementwise", "limits"))
# Native escape hatch deliberately limited to existing single-output instructions.
NATIVE = frozenset(("generate", "concat", "transform", *ADVANCED, *OPS)) - {"range_tensor"}
RESERVED = frozenset((*OPS, *TRANSFORMS, "onnx", "tokenizer_file", "options", "repository",
                      "infer", "bound_infer", "parallel", "concat", "native", "sequence_meta",
                      "emit", "drop", "range", "inference"))


@dataclass(frozen=True)
class Slot:
    name: str


@dataclass(frozen=True)
class Record:
    fields: dict[str, Slot]


class Lowerer:
    def __init__(self, unit, context):
        self.unit, self.context = unit, context
        self.recipe = {"recipe_version": 1, "name": "REPY inference", "models": {},
                       "inputs": {}, "pipeline": [], "outputs": {},
                       "strict_types": True}
        self.models, self.tokenizers, self.values = {}, {}, {}
        self.steps = self.recipe["pipeline"]
        self.counter = 0
        self.total = 0
        self.depth = 0

    def fail(self, node, message):
        raise self.unit.error(node, message)

    def need(self, ok, node, message):
        if not ok:
            self.fail(node, message)

    def identifier(self, node):
        self.need(isinstance(node, ast.Name), node, "Expected an identifier")
        name = node.id
        self.need(name.isascii() and not name.startswith("_ipx_") and len(name) <= 64,
                  node, "Identifier must be ASCII, <=64 characters, and not reserved")
        return name

    def fresh(self, node):
        self.counter += 1
        self.need(self.counter <= 200, node, "Too many temporary slots; split the recipe")
        return Slot(f"_ipx_{self.counter}")

    def emit(self, node, op, **fields):
        self.total += 1
        self.need(self.total <= 4096, node, "Too many declared instructions")
        self.steps.append({"op": op, **fields})

    def advanced(self, node):
        self.need(self.recipe.get("advanced") is True, node, "Operation requires options(advanced=True)")

    def literal(self, node):
        # Only JSON-compatible literals, not Python evaluation or name lookup.
        if isinstance(node, ast.Constant):
            value = node.value
            if value is None or type(value) in (str, bool, int):
                if type(value) is int:
                    self.need(-(2**63) <= value < 2**63, node, "Integer literal exceeds int64")
                return value
            if type(value) is float and math.isfinite(value):
                return value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = self.literal(node.operand)
            self.need(type(v) in (int, float), node, "Expected numeric literal")
            v = -v if isinstance(node.op, ast.USub) else v
            self.need(type(v) is not int or -(2**63) <= v < 2**63, node, "Integer literal exceeds int64")
            return v
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.literal(x) for x in node.elts]
        if isinstance(node, ast.Dict):
            out = {}
            for k, v in zip(node.keys, node.values):
                self.need(k is not None, node, "Dictionary unpacking is unsupported")
                key = self.literal(k)
                self.need(isinstance(key, str) and key not in out, k, "Expected unique string key")
                out[key] = self.literal(v)
            return out
        self.fail(node, "Expected a JSON literal")

    def keywords(self, call):
        out = {}
        for kw in call.keywords:
            self.need(kw.arg is not None and kw.arg not in out, kw, "No keyword unpacking or duplicates")
            out[kw.arg] = kw.value
        return out

    def fields(self, call, required, optional):
        kw = self.keywords(call)
        self.need(set(required) <= kw.keys() <= set(required) | set(optional), call,
                  "Missing or unsupported keyword arguments")
        return {k: self.literal(v) for k, v in kw.items()}

    def path(self, node):
        value = self.literal(node)
        self.need(isinstance(value, str) and len(value) <= 1024
                  and all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) and part not in (".", "..")
                          for part in value.split("/")), node, "Expected safe relative artifact path")
        return value

    def annotation(self, node):
        if isinstance(node, ast.Name) and node.id in self.context.types:
            return {"type": self.context.types[node.id]}
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "Tensor":
            parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            self.need(bool(parts), node, "Tensor requires a dtype")
            dtype = parts[0].id if isinstance(parts[0], ast.Name) else self.literal(parts[0])
            self.need(isinstance(dtype, str) and dtype in DTYPES - {"string", "bytes", "messages"},
                      node, "Unknown tensor dtype")
            shape = [self.literal(x) for x in parts[1:]]
            self.need(len(shape) <= 8 and all(type(x) is int and 0 <= x <= 2**31-1 for x in shape),
                      node, "Tensor dimensions must be nonnegative integers; 0 means dynamic")
            return {"type": dtype, **({"shape": shape} if len(parts) > 1 else {})}
        self.fail(node, "Use a supported type or Tensor[dtype, dimensions...]")

    def module(self):
        fn = None
        for node in self.unit.tree.body:
            if isinstance(node, ast.FunctionDef):
                self.need(fn is None, node, "Exactly one inference function is supported")
                fn = node
                continue
            self.need(fn is None, node, "Declarations must precede the inference function")
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
                call = node.value
                self.need(not call.args, call, "Declarations require keyword arguments")
                if call.func.id == "options":
                    self.need(not getattr(self, "_options", False), call, "Duplicate options")
                    self._options = True
                    values = self.fields(call, (), OPTIONS)
                    for k, v in values.items():
                        self.need((isinstance(v, dict) if k == "limits" else type(v) is bool),
                                  call, f"Invalid option {k}")
                    self.recipe.update(values)
                    continue
                if call.func.id == "repository":
                    self.need("repository" not in self.recipe, call, "Duplicate repository")
                    values = self.fields(call, ("id", "revision", "files"), ("sha256",))
                    self.need(isinstance(values["revision"], str) and re.fullmatch(r"[a-fA-F0-9]{40}", values["revision"]),
                              call, "Repository requires a pinned 40-character commit")
                    self.recipe["repository"] = values
                    continue
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
                name = self.identifier(node.targets[0])
                call = node.value
                self.need(name not in self.models and name not in self.tokenizers and name not in RESERVED,
                          node, "Duplicate or reserved declaration")
                self.need(len(call.args) == 1, call, "Declaration requires one artifact path")
                path = self.path(call.args[0])
                if call.func.id == "onnx":
                    execution = self.fields(call, (), EXECUTION)
                    self.models[name] = {"path": path, **({"execution": execution} if execution else {})}
                    continue
                if call.func.id == "tokenizer_file":
                    self.need(not call.keywords, call, "Unexpected tokenizer option")
                    self.tokenizers[name] = path
                    continue
            self.fail(node, "Unsupported module statement; only model/tokenizer/repository/options declarations")
        self.need(fn is not None and 1 <= len(self.models) <= 32, self.unit.tree, "Declare 1–32 ONNX graphs and an inference function")
        self.recipe["models"] = self.models
        self.function(fn)
        self.need(bool(self.steps), fn, "Inference must emit at least one operation")
        self.need(bool(self.recipe["inputs"]), fn, "Declare at least one input")
        self.need(len(self.recipe["outputs"]) <= 256, fn, "Output count exceeds runtime limit")
        self.need(not self.recipe.get("reclaim_unused") or not any(s["op"] in ("if", "repeat") for s in self.steps), fn, "Automatic reclamation currently requires a straight-line recipe")
        self.need(not (self.depth or len(self.recipe["inputs"]) > 64), fn, "Input limit exceeded")
        return self.recipe

    def function(self, fn):
        self.need(len(fn.decorator_list) == 1 and isinstance(fn.decorator_list[0], ast.Name)
                  and fn.decorator_list[0].id == "inference", fn, "Use @inference")
        args = fn.args
        self.need(not (args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults),
                  fn, "Use required annotated positional parameters")
        self.need(fn.returns is None and not getattr(fn, "type_params", []), fn, "Output types are inferred; no generic functions")
        self.recipe["name"] = fn.name
        for arg in args.args:
            name = arg.arg
            self.need(name.isascii() and not name.startswith("_ipx_") and len(name) <= 64
                      and name not in self.models and name not in self.tokenizers and name not in RESERVED, arg, "Invalid input name")
            self.recipe["inputs"][name] = self.annotation(arg.annotation)
            self.values[name] = Slot(name)
        self.need(bool(fn.body) and isinstance(fn.body[-1], ast.Return), fn, "Inference must end with return")
        self.statements(fn.body[:-1])
        ret = fn.body[-1]
        self.need(ret.value is not None, ret, "Return a tensor or dictionary of named outputs")
        if isinstance(ret.value, ast.Dict):
            for k, v in zip(ret.value.keys, ret.value.values):
                self.need(k is not None, ret, "No output unpacking")
                name = self.literal(k)
                self.need(isinstance(name, str) and 0 < len(name) <= 128 and name not in self.recipe["outputs"],
                          k, "Invalid or duplicate output name")
                self.recipe["outputs"][name] = self.slot(v).name
        else:
            self.recipe["outputs"]["result"] = self.slot(ret.value).name
        self.need(bool(self.recipe["outputs"]), ret, "Return at least one output")

    def slot(self, node):
        value = self.expr(node)
        self.need(isinstance(value, Slot), node, "Expected a tensor/value, select a record field")
        return value

    def graph_call(self, call, outputs, bound=None):
        self.need(isinstance(call.func, ast.Name) and call.func.id in self.models and not call.args,
                  call, "Graph calls require named ONNX inputs")
        inputs = {k: self.slot(v).name for k, v in self.keywords(call).items()}
        self.need(bool(inputs) and bool(outputs) and len(set(outputs)) == len(outputs), call, "Invalid graph bindings")
        values = {k: self.fresh(call) for k in outputs}
        if bound is None:
            self.emit(call, "infer", model=call.func.id, inputs=inputs, outputs={k: v.name for k, v in values.items()})
        else:
            self.advanced(call)
            self.emit(call, "bound_infer", model=call.func.id, inputs=inputs,
                      outputs={k: {"slot": v.name, **bound[k]} for k, v in values.items()})
        return Record(values)

    def native_value(self, node):
        # Explicit source references are bare known variables or record fields.
        if isinstance(node, ast.Name) or isinstance(node, ast.Attribute):
            return self.slot(node).name
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.native_value(v) for v in node.elts]
        if isinstance(node, ast.Dict):
            out = {}
            for k, v in zip(node.keys, node.values):
                self.need(k is not None, node, "No dictionary unpacking")
                key = self.literal(k)
                self.need(isinstance(key, str) and key not in out, k, "Expected unique string key")
                out[key] = self.native_value(v)
            return out
        return self.literal(node)

    def expr(self, node):
        if isinstance(node, ast.Name):
            name = self.identifier(node)
            self.need(name in self.values, node, f"Undefined value {name}")
            return self.values[name]
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id in self.models:
                return self.graph_call(node.value, [node.attr]).fields[node.attr]
            value = self.expr(node.value)
            self.need(isinstance(value, Record) and node.attr in value.fields, node, "Unknown record field")
            return value.fields[node.attr]
        if isinstance(node, ast.BinOp):
            self.advanced(node)
            operators = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}
            left, right = self.slot(node.left), self.slot(node.right)
            out = self.fresh(node)
            if isinstance(node.op, ast.MatMult):
                self.emit(node, "matmul", left=left.name, right=right.name, output=out.name)
            else:
                self.need(type(node.op) in operators, node, "Unsupported tensor operator")
                self.emit(node, "binary", left=left.name, right=right.name, operator=operators[type(node.op)], output=out.name)
            return out
        self.need(isinstance(node, ast.Call), node, "Use a registered inference operation or explicit constant")
        call = node
        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id in self.tokenizers:
            path = self.tokenizers[call.func.value.id]
            self.need(len(call.args) == 1, call, "Tokenizer operation expects one value")
            source = self.slot(call.args[0]).name
            if call.func.attr == "encode":
                kw = self.keywords(call)
                self.need("max_length" in kw and kw.keys() <= {"max_length", "pair", "pad_to_max", "pad_token", "special_tokens"},
                          call, "Tokenizer requires max_length; unknown option")
                opts = {k: self.slot(v).name if k == "pair" else self.literal(v) for k, v in kw.items()}
                fields = {k: self.fresh(call) for k in ("ids", "mask", "types")}
                self.emit(call, "tokenize", source=source, tokenizer=path, output=fields["ids"].name,
                          mask=fields["mask"].name, token_type_ids=fields["types"].name, **opts)
                return Record(fields)
            if call.func.attr == "decode":
                self.need(not call.keywords, call, "Unexpected decode options")
                out = self.fresh(call)
                self.emit(call, "decode", source=source, tokenizer=path, output=out.name)
                return out
            self.fail(call, "Unknown tokenizer operation")
        self.need(isinstance(call.func, ast.Name), call, "Unknown callable")
        name = call.func.id
        if name in ("infer", "bound_infer"):
            self.need(len(call.args) == 1 and isinstance(call.args[0], ast.Call), call, "Pass a graph call")
            kw = self.keywords(call)
            self.need(set(kw) == {"outputs"}, call, "Specify outputs")
            spec = self.literal(kw["outputs"])
            if name == "infer":
                self.need(isinstance(spec, list) and all(isinstance(x, str) and x for x in spec), call, "Outputs must be a nonempty-name string list")
                return self.graph_call(call.args[0], spec)
            self.need(isinstance(spec, dict) and all(isinstance(v, dict) and set(v) <= {"device", "device_id"} for v in spec.values()),
                      call, "Bound outputs must map names to device options")
            return self.graph_call(call.args[0], list(spec), spec)
        if name == "parallel":
            self.advanced(call)
            self.need(not call.args, call, "Use named parallel outputs")
            jobs, fields, seen = [], {}, set()
            kw = self.keywords(call)
            self.need(2 <= len(kw) <= 8, call, "Parallel requires 2–8 independent graphs")
            for key, expr in kw.items():
                self.need(isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Call)
                          and isinstance(expr.value.func, ast.Name)
                          and expr.value.func.id in self.models and not expr.value.args,
                          expr, "Expected graph(...).output")
                model = expr.value.func.id
                self.need(model not in seen, expr, "Parallel graphs must be distinct sessions")
                seen.add(model)
                inputs = {k: self.slot(v).name for k, v in self.keywords(expr.value).items()}
                self.need(bool(inputs), expr, "Graph needs inputs")
                dest = self.fresh(expr)
                jobs.append({"model": model, "inputs": inputs, "outputs": {expr.attr: dest.name}})
                fields[key] = dest
            self.emit(call, "parallel", graphs=jobs)
            return Record(fields)
        if name == "concat":
            self.advanced(call)
            self.need(len(call.args) == 1 and isinstance(call.args[0], (ast.List, ast.Tuple)), call, "Pass a list of tensors")
            sources = [self.slot(x).name for x in call.args[0].elts]
            self.need(bool(sources), call, "Concat requires tensors")
            opts = self.fields(call, ("axis",), ())
            out = self.fresh(call)
            self.emit(call, "concat", sources=sources, output=out.name, **opts)
            return out
        if name == "native":
            self.advanced(call)
            self.need(len(call.args) == 1, call, "native expects one operation name")
            op = self.literal(call.args[0])
            self.need(isinstance(op, str) and op in NATIVE, call, "Unsupported native single-output operation")
            fields = self.keywords(call)
            self.need(not ({"op", "output"} & fields.keys()), call, "Output slot is compiler-managed")
            out = self.fresh(call)
            self.emit(call, op, output=out.name, **{k: self.native_value(v) for k, v in fields.items()})
            return out
        if name == "sequence_meta":
            self.need(len(call.args) == 1 and not call.keywords, call, "sequence_meta expects one mask")
            mask = self.slot(call.args[0])
            fields = {k: self.fresh(call) for k in ("attention", "position")}
            self.emit(call, "sequence_meta", mask=mask.name, **{k: v.name for k, v in fields.items()})
            return Record(fields)
        if name in TRANSFORMS:
            self.need(len(call.args) == 1, call, "Transform expects one source")
            source = self.slot(call.args[0])
            required, optional = TRANSFORMS[name]
            opts = self.fields(call, required, optional)
            out = self.fresh(call)
            self.emit(call, "transform", source=source.name, output=out.name, operations=[{"op": name, **opts}])
            return out
        self.need(name in self.context.intrinsics, call, f"Unknown inference operation {name}")
        sources, required, optional = self.context.intrinsics[name]
        op = "range" if name == "range_tensor" else name
        if op in ADVANCED:
            self.advanced(call)
        self.need(len(call.args) == len(sources), call, f"{name} expects {len(sources)} positional values")
        fields = {k: self.slot(v).name for k, v in zip(sources, call.args)}
        fields.update(self.fields(call, required, optional))
        out = self.fresh(call)
        self.emit(call, op, output=out.name, **fields)
        return out

    def assign(self, node):
        self.need(len(node.targets) == 1, node, "Chained assignment is unsupported")
        name = self.identifier(node.targets[0])
        self.need(name not in self.models and name not in self.tokenizers and name not in RESERVED, node, "Cannot rebind a declaration or intrinsic")
        value = self.expr(node.value)
        old = self.values.get(name)
        if isinstance(value, Record):
            self.need(old is None and self.depth == 0, node, "Records cannot be rebound or assigned in control flow")
            self.values[name] = value
        else:
            self.need(not isinstance(old, Record), node, "Cannot overwrite a record")
            # Stable slot names preserve loop-carried assignment semantics.
            self.emit(node, "copy", source=value.name, output=name)
            self.values[name] = Slot(name)

    def statements(self, nodes):
        for node in nodes:
            if isinstance(node, ast.Assign):
                self.assign(node)
            elif isinstance(node, ast.For):
                self.advanced(node)
                self.need(not node.orelse and self.depth < 8 and isinstance(node.iter, ast.Call)
                          and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range"
                          and len(node.iter.args) == 1 and not node.iter.keywords,
                          node, "Only bounded for i in range(constant) is supported")
                count = self.literal(node.iter.args[0])
                self.need(type(count) is int and 1 <= count <= 4096, node, "Invalid loop bound")
                index = self.identifier(node.target)
                self.need(index not in self.values and index not in self.models and index not in self.tokenizers and index not in RESERVED,
                          node, "Loop index must be fresh")
                self.values[index] = Slot(index)
                parent = self.steps
                self.steps = []
                self.depth += 1
                self.statements(node.body)
                self.depth -= 1
                body, self.steps = self.steps, parent
                self.emit(node, "repeat", count=count, index=index, steps=body)
            elif isinstance(node, ast.If):
                self.advanced(node)
                self.need(self.depth < 8 and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1
                          and isinstance(node.test.ops[0], ast.Eq), node, "Use if value == integer")
                condition = self.slot(node.test.left)
                equals = self.literal(node.test.comparators[0])
                self.need(type(equals) is int, node, "Condition requires integer equality")
                parent, original = self.steps, dict(self.values)
                self.steps = []
                self.depth += 1
                self.statements(node.body)
                then, a = self.steps, dict(self.values)
                self.steps, self.values = [], dict(original)
                self.statements(node.orelse)
                otherwise, b = self.steps, self.values
                self.depth -= 1
                self.steps = parent
                self.values = {k: v for k, v in a.items() if k in b and v == b[k]}
                self.emit(node, "if", condition={"source": condition.name, "equals": equals},
                          then=then, otherwise=otherwise)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
                call = node.value
                self.advanced(call)
                self.need(len(call.args) == 1, call, "Expected one value")
                if call.func.id == "emit":
                    opts = self.fields(call, ("name",), ())
                    self.emit(call, "emit", source=self.slot(call.args[0]).name, **opts)
                elif call.func.id == "drop":
                    self.need(not call.keywords, call, "Unexpected drop arguments")
                    name = self.identifier(call.args[0])
                    self.need(name in self.values and isinstance(self.values[name], Slot), call, "Drop requires a named tensor")
                    self.emit(call, "drop", source=self.values.pop(name).name)
                else:
                    self.fail(call, "Unsupported statement operation")
            elif isinstance(node, ast.Pass):
                continue
            else:
                self.fail(node, "Unsupported inference statement")


def _emit(unit, context):
    recipe = Lowerer(unit, context).module()
    artifact = json.dumps(recipe, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    if len(artifact.encode("utf-8")) > 1024 * 1024:
        raise unit.error(unit.tree, "Compiled recipe exceeds IPXml 1 MiB limit")
    return artifact


class IPXmlPlugin:
    api_version = 1

    def register(self, registry):
        registry.register_target(Target("ipxml", ".recipe.yaml", _emit))
        for name, dtype in TYPES.items():
            registry.register_type("ipxml", name, dtype)
        for name, spec in OPS.items():
            registry.register_intrinsic("ipxml", name, spec)


plugin = IPXmlPlugin()


def compile_recipe(source: str, *, filename: str = "<source>") -> str:
    """Compile using the same registered target, without entry-point discovery."""
    from restructuredpython.plugins import compile_source
    registry = Registry()
    plugin.register(registry)
    return compile_source(source, target="ipxml", registry=registry, filename=filename)
