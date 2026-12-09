use std::{collections::HashMap, time::Instant};
use anyhow::{Context, Result, anyhow};
use image::{DynamicImage, GenericImageView};
use ipxcs_core::{Tensor as CoreTensor, apply_ops, argmax, softmax, topk_indices, topk_values};
use ipxml_schema::{DecodeSpec, InputSpec, IpxmlApp, ModelInputBinding, OutputSpec, TensorSpec};
use ipxml_ui_core::{InputValue, OutputValue, find_input};
use ndarray::{Array3, ArrayD, Axis, IxDyn};
use ort::{session::Session, value::{Tensor, ValueType}};
use rhai::{Engine, Scope};

pub struct ModelEntry {
    pub id: String,
    pub bytes: Vec<u8>,
    /// Direct project models are loaded by path to preserve ONNX external-data resolution.
    pub file: Option<std::path::PathBuf>,
    pub inputs: Option<Vec<ModelInputBinding>>,
    pub when: Option<String>,
    pub rules: Option<Vec<ipxml_schema::RuleSpec>>,
}

pub struct PipelineRunner {
    models: Vec<ModelRunner>,
}

struct ModelRunner {
    id: String,
    session: Session,
    input_meta: HashMap<String, InputMeta>,
    input_bindings: Option<Vec<ModelInputBinding>>,
    when: Option<String>,
    rules: Option<Vec<ipxml_schema::RuleSpec>>,
}

#[derive(Debug, Clone)]
struct InputMeta {
    name: String,
    shape: Vec<i64>,
}

impl PipelineRunner {
    pub fn new(models: Vec<ModelEntry>) -> Result<Self> {
        Self::from_entries(&models, None)
    }

    /// Load one independent session per model. Sessions are reused across requests.
    pub fn from_entries(models: &[ModelEntry], intra_threads: Option<usize>) -> Result<Self> {
        if models.is_empty() {
            return Err(anyhow!("No models provided"));
        }

        let mut runners = Vec::new();
        for entry in models {
            let mut builder = Session::builder()?;
            if let Some(threads) = intra_threads {
                builder = builder.with_intra_threads(threads).map_err(|e| anyhow!("configure ONNX threads: {e}"))?;
            }
            let session = match &entry.file {
                Some(path) => builder.commit_from_file(path).context("load file-backed ONNX model")?,
                None => builder.commit_from_memory(&entry.bytes).context("load bundled ONNX model")?,
            };

            let input_meta = session
                .inputs()
                .iter()
                .map(|input| {
                    let meta = InputMeta {
                        name: input.name().to_string(),
                        shape: outlet_shape(input.dtype()),
                    };
                    (meta.name.clone(), meta)
                })
                .collect();

            runners.push(ModelRunner {
                id: entry.id.clone(),
                session,
                input_meta,
                input_bindings: entry.inputs.clone(),
                when: entry.when.clone(),
                rules: entry.rules.clone(),
            });
        }

        Ok(Self { models: runners })
    }

    /// Describe the actual ONNX graph signatures, rather than trusting only the manifest.
    pub fn signatures(&self) -> serde_json::Value {
        serde_json::Value::Array(self.models.iter().map(|model| {
            let inputs = model.session.inputs().iter().map(|i| serde_json::json!({
                "name": i.name(), "shape": outlet_shape(i.dtype()), "type": format!("{:?}", i.dtype())
            })).collect::<Vec<_>>();
            let outputs = model.session.outputs().iter().map(|o| serde_json::json!({
                "name": o.name(), "shape": outlet_shape(o.dtype()), "type": format!("{:?}", o.dtype())
            })).collect::<Vec<_>>();
            serde_json::json!({"id": model.id, "inputs": inputs, "outputs": outputs})
        }).collect())
    }

    /// Check names and dependencies against the loaded model graph before accepting traffic.
    pub fn validate_contract(&self, app: &IpxmlApp) -> Result<()> {
        let mut previous: HashMap<&str, std::collections::HashSet<&str>> = HashMap::new();
        for model in &self.models {
            let bindings: Vec<(&str, &str)> = match &model.input_bindings {
                Some(bindings) => bindings.iter().map(|b| (b.name.as_str(), b.source.as_str())).collect(),
                None => model.input_meta.keys().map(|name| (name.as_str(), name.as_str())).collect(),
            };
            if bindings.len() != model.input_meta.len() {
                return Err(anyhow!("Model {} must bind all graph inputs", model.id));
            }
            let mut bound = std::collections::HashSet::new();
            for (name, source) in bindings {
                if !model.input_meta.contains_key(name) || !bound.insert(name) {
                    return Err(anyhow!("Invalid or duplicate input binding {name} for {}", model.id));
                }
                if model.input_bindings.as_ref().and_then(|bs| bs.iter().find(|b| b.name == name)).is_some_and(|b| b.constant.is_some()) {
                    continue;
                }
                if let Some((id, output)) = source.split_once(':') {
                    if !previous.get(id).is_some_and(|outputs| outputs.contains(output)) {
                        return Err(anyhow!("Unknown upstream output {source} for {}", model.id));
                    }
                } else if find_input(app, source).is_none() {
                    return Err(anyhow!("Unknown manifest input {source} for {}", model.id));
                }
            }
            previous.insert(model.id.as_str(), model.session.outputs().iter().map(|o| o.name()).collect());
        }
        for spec in &app.outputs {
            let source = spec.source.as_deref().unwrap_or(&spec.id);
            if matches!(spec.kind.as_str(), "audio" | "video") && find_input(app, source).is_some() { continue; }
            let id = resolve_output_model_id(spec, &self.models)?;
            if !previous.get(id.as_str()).is_some_and(|outputs| outputs.contains(source)) {
                return Err(anyhow!("Output {} references unknown graph output {id}:{source}", spec.id));
            }
        }
        Ok(())
    }

    /// Infer numeric tensor endpoints directly from a single model's loaded graph.
    /// Explicit manifests are required for multi-model inference.
    pub fn complete_manifest(&self, app: &mut IpxmlApp) -> Result<()> {
        if (app.inputs.is_empty() || app.outputs.is_empty()) && self.models.len() != 1 {
            return Err(anyhow!("Multi-model deployments require explicit inputs and outputs"));
        }
        if let Some(model) = self.models.first() {
            if app.inputs.is_empty() {
                app.inputs = model.session.inputs().iter().map(|i| {
                    let name = i.name().to_string();
                    ipxml_schema::InputSpec {
                        id: name.clone(), label: name, kind: "tensor".into(),
                        choices: None, media: None, fields: None, when: None, rules: None,
                        tensor: Some(TensorSpec { shape: Some(outlet_shape(i.dtype()).iter().map(|&d| if d > 0 { d as usize } else { 0 }).collect()), layout: None, normalize: None }),
                        preprocess: None,
                    }
                }).collect();
            }
            if app.outputs.is_empty() {
                app.outputs = model.session.outputs().iter().map(|o| {
                    let name = o.name().to_string();
                    ipxml_schema::OutputSpec {
                        id: name.clone(), label: name.clone(), kind: "tensor".into(), media: None,
                        when: None, rules: None, tensor: None, source: Some(name), model: None,
                        postprocess: None, labels: None, decode: None,
                    }
                }).collect();
            }
        }
        self.validate_contract(app)
    }

    pub fn run(
        &mut self,
        app: &IpxmlApp,
        inputs: &HashMap<String, InputValue>,
        labels: &HashMap<String, Vec<String>>,
    ) -> Result<HashMap<String, OutputValue>> {
        Ok(self.run_profiled(app, inputs, labels)?.outputs)
    }

    pub fn run_profiled(
        &mut self,
        app: &IpxmlApp,
        inputs: &HashMap<String, InputValue>,
        labels: &HashMap<String, Vec<String>>,
    ) -> Result<RunReport> {
        let total_start = Instant::now();
        let mut stages = Vec::new();
        let mut model_outputs: HashMap<(String, String), CoreTensor> = HashMap::new();

        let mut executed = std::collections::HashSet::new();
        for model in &mut self.models {
            if !should_run_model(model, inputs) {
                stages.push(serde_json::json!({"model": model.id, "skipped": true}));
                continue;
            }
            executed.insert(model.id.clone());
            let start = Instant::now();
            let input_values = build_model_inputs(model, app, inputs, &model_outputs)?;
            let preprocess_ms = start.elapsed().as_secs_f64() * 1000.0;
            let infer_start = Instant::now();
            let outputs = model
                .session
                .run(input_values)
                .context("execute ONNX model")?;
            let inference_ms = infer_start.elapsed().as_secs_f64() * 1000.0;
            let extract_start = Instant::now();

            for (name, value) in outputs.iter() {
                let tensor = extract_output_tensor_ref(&value)?;
                bounded_elements(tensor.shape())?;
                if tensor.data.iter().any(|v| !v.is_finite()) {
                    return Err(anyhow!("Model '{}' returned non-finite values for '{}'", model.id, name));
                }
                model_outputs.insert((model.id.clone(), name.to_string()), tensor);
            }
            stages.push(serde_json::json!({"model": model.id, "preprocess_ms": preprocess_ms, "inference_ms": inference_ms, "extract_ms": extract_start.elapsed().as_secs_f64() * 1000.0}));
        }

        let post_start = Instant::now();
        let mut result = HashMap::new();
        for spec in &app.outputs {
            let source = spec.source.as_deref().unwrap_or(&spec.id);
            let kind = spec.kind.trim().to_ascii_lowercase();
            if kind == "audio" {
                if let Some(InputValue::AudioPath(path)) = inputs.get(source) {
                    result.insert(spec.id.clone(), OutputValue::AudioPath(path.clone()));
                    continue;
                }
            }
            if kind == "video" {
                if let Some(InputValue::VideoPath(path)) = inputs.get(source) {
                    result.insert(spec.id.clone(), OutputValue::VideoPath(path.clone()));
                    continue;
                }
            }
            let model_id = resolve_output_model_id(spec, &self.models)?;
            if let Some(tensor) = model_outputs.get(&(model_id.clone(), source.to_string())) {
                let labels = labels.get(&spec.id);
                let output_value = process_output_tensor(tensor.clone(), spec, labels, inputs)?;
                result.insert(spec.id.clone(), output_value);
            } else {
                if executed.contains(&model_id) {
                    return Err(anyhow!("Model '{}' did not produce output '{}'", model_id, source));
                }
            }
        }

        Ok(RunReport { outputs: result, stages, postprocess_ms: post_start.elapsed().as_secs_f64() * 1000.0, total_ms: total_start.elapsed().as_secs_f64() * 1000.0 })
    }
}

pub struct RunReport {
    pub outputs: HashMap<String, OutputValue>,
    pub stages: Vec<serde_json::Value>,
    pub postprocess_ms: f64,
    pub total_ms: f64,
}

fn build_model_inputs(
    model: &ModelRunner,
    app: &IpxmlApp,
    inputs: &HashMap<String, InputValue>,
    model_outputs: &HashMap<(String, String), CoreTensor>,
) -> Result<Vec<(String, Tensor<f32>)>> {
    let bindings: Vec<ModelInputBinding> = match &model.input_bindings {
        Some(bindings) => bindings.clone(),
        None => model.input_meta.values().map(|meta| ModelInputBinding {
            name: meta.name.clone(), source: meta.name.clone(), constant: None, preprocess: None,
        }).collect(),
    };

    let mut input_values: Vec<(String, Tensor<f32>)> = Vec::new();
    for binding in bindings {
        let input_name = binding.name;
        let source = binding.source;
        let meta = model.input_meta.get(&input_name).with_context(|| format!("Unknown graph input {input_name}"))?;
        let mut tensor = if let Some(constant) = binding.constant {
            let count = bounded_elements(&constant.shape)?;
            if constant.data.len() != count { return Err(anyhow!("Constant tensor length does not match shape")); }
            CoreTensor::new(ArrayD::from_shape_vec(IxDyn(&constant.shape), constant.data)?)
        } else if let Some((model_id, output_name)) = parse_model_output_source(&source) {
            model_outputs.get(&(model_id, output_name)).cloned()
                .with_context(|| format!("Missing upstream tensor {source} for input {input_name}"))?
        } else {
            let spec = find_input(app, &source).with_context(|| format!("Missing input spec for {source}"))?;
            let value = inputs.get(&source).with_context(|| format!("Missing input value for {source}"))?;
            build_input_array(meta, spec, value, inputs)?
        };
        if let Some(ops) = &binding.preprocess {
            let resolved = resolve_conditional_ops(ops, inputs);
            tensor = apply_ops(tensor, &resolved)?;
        }
        bounded_elements(tensor.shape())?;
        validate_model_shape(&meta.shape, tensor.shape())?;
        if tensor.data.iter().any(|v| !v.is_finite()) { return Err(anyhow!("Non-finite tensor for {input_name}")); }
        input_values.push((input_name, Tensor::from_array(tensor.into_data()).context("create model input")?));
    }

    Ok(input_values)
}

fn parse_model_output_source(source: &str) -> Option<(String, String)> {
    let (model_id, output_name) = source.split_once(':')?;
    if model_id.is_empty() || output_name.is_empty() {
        None
    } else {
        Some((model_id.to_string(), output_name.to_string()))
    }
}

fn resolve_output_model_id(spec: &OutputSpec, models: &[ModelRunner]) -> Result<String> {
    if let Some(model_id) = &spec.model {
        if models.iter().any(|m| &m.id == model_id) {
            return Ok(model_id.clone());
        }
        return Err(anyhow!(
            "Unknown model id '{}' for output '{}'",
            model_id,
            spec.id
        ));
    }
    if models.len() == 1 {
        Ok(models[0].id.clone())
    } else {
        Err(anyhow!(
            "Output '{}' must specify a model when multiple models are present",
            spec.id
        ))
    }
}

fn build_input_array(
    input: &InputMeta,
    spec: &InputSpec,
    value: &InputValue,
    inputs: &HashMap<String, InputValue>,
) -> Result<CoreTensor> {
    let shape = resolve_shape(spec.tensor.as_ref(), &input.shape, value)?;
    let array = match value {
        InputValue::Tensor { shape, data } => {
            let count = bounded_elements(shape)?;
            if count != data.len() || data.iter().any(|v| !v.is_finite()) {
                return Err(anyhow!("Invalid tensor data for {}", spec.id));
            }
            ArrayD::from_shape_vec(IxDyn(shape), data.clone()).context("create supplied tensor")?
        },
        InputValue::Number(num) => scalar_to_array(*num as f32, &shape),
        InputValue::NumberList(values) => number_list_to_array(values, &shape)?,
        InputValue::Bool(flag) => scalar_to_array(if *flag { 1.0 } else { 0.0 }, &shape),
        InputValue::Choice(choice) => {
            let parsed = choice.parse::<f32>().unwrap_or(0.0);
            scalar_to_array(parsed, &shape)
        }
        InputValue::Choices(choices) => {
            let parsed = choices
                .iter()
                .map(|v| v.parse::<f64>().unwrap_or(0.0))
                .collect::<Vec<_>>();
            number_list_to_array(&parsed, &shape)?
        }
        InputValue::Text(_) => {
            return Err(anyhow!("Text input '{}' needs an external tokenizer or a numeric tensor", spec.id));
        }
        InputValue::ImagePath(path) => image_to_array(path, spec, &shape)?,
        InputValue::ImageBytes(bytes) => {
            let reader = image::io::Reader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
            decode_image(reader, spec, &shape)?
        },
        InputValue::AudioPath(path) => audio_to_array(path, &shape)?,
        InputValue::VideoPath(path) => video_to_array(path, spec, &shape)?,
    };

    let mut tensor = CoreTensor::new(array);
    if let Some(ops) = &spec.preprocess {
        let resolved = resolve_conditional_ops(ops, inputs);
        tensor = apply_ops(tensor, &resolved)?;
    }
    bounded_elements(tensor.shape())?;
    Ok(tensor)
}

pub const MAX_TENSOR_ELEMENTS: usize = 16 * 1024 * 1024;

pub fn bounded_elements(shape: &[usize]) -> Result<usize> {
    if shape.len() > 8 { return Err(anyhow!("Tensor rank exceeds 8")); }
    let count = shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| anyhow!("Tensor shape overflow"))?;
    if count == 0 || count > MAX_TENSOR_ELEMENTS || shape.iter().any(|&d| d > MAX_TENSOR_ELEMENTS) {
        return Err(anyhow!("Tensor element limit exceeded or empty dimension"));
    }
    Ok(count)
}

fn validate_model_shape(expected: &[i64], actual: &[usize]) -> Result<()> {
    if expected.len() != actual.len() || expected.iter().zip(actual).any(|(&e, &a)| e >= 0 && e as usize != a) {
        return Err(anyhow!("Model shape mismatch: expected {expected:?}, received {actual:?}"));
    }
    Ok(())
}

fn resolve_shape(
    tensor: Option<&TensorSpec>, model_shape: &[i64], value: &InputValue,
) -> Result<Vec<usize>> {
    if let InputValue::Tensor { shape, .. } = value { bounded_elements(shape)?; return Ok(shape.clone()); }
    let mut shape = tensor.and_then(|spec| spec.shape.clone()).unwrap_or_else(|| {
        model_shape.iter().map(|&d| if d > 0 { d as usize } else { 0 }).collect()
    });
    if matches!(value, InputValue::ImagePath(_) | InputValue::ImageBytes(_)) {
        if shape.is_empty() { return Ok(vec![1, 1, 1, 1]); }
        // Image sizing can be resolved from the file; check concrete output later.
        let concrete: Vec<_> = shape.iter().map(|&d| d.max(1)).collect();
        bounded_elements(&concrete)?;
        return Ok(shape);
    }
    let dynamic: Vec<_> = shape.iter().enumerate().filter_map(|(i, &d)| (d == 0).then_some(i)).collect();
    if !dynamic.is_empty() {
        if let InputValue::NumberList(values) = value {
            if dynamic.len() != 1 { return Err(anyhow!("Multiple dynamic axes require explicit tensor shape")); }
            let fixed = shape.iter().filter(|&&d| d != 0).try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| anyhow!("Tensor shape overflow"))?;
            if values.len() % fixed != 0 { return Err(anyhow!("Input length does not match fixed dimensions")); }
            shape[dynamic[0]] = values.len() / fixed;
        } else {
            for axis in dynamic { shape[axis] = 1; }
        }
    }
    bounded_elements(&shape)?;
    Ok(shape)
}

fn outlet_shape(dtype: &ValueType) -> Vec<i64> {
    match dtype {
        ValueType::Tensor { shape, .. } => shape.to_vec(),
        _ => Vec::new(),
    }
}

fn scalar_to_array(value: f32, shape: &[usize]) -> ArrayD<f32> {
    if shape.is_empty() {
        return ArrayD::from_elem(IxDyn(&[]), value);
    }
    ArrayD::from_elem(IxDyn(shape), value)
}

fn number_list_to_array(values: &[f64], shape: &[usize]) -> Result<ArrayD<f32>> {
    let size = bounded_elements(shape)?;
    if values.len() != size { return Err(anyhow!("Expected {size} values, received {}", values.len())); }
    ArrayD::from_shape_vec(IxDyn(shape), values.iter().map(|&v| v as f32).collect()).context("create tensor from numeric list")
}

fn audio_to_array(path: &str, shape: &[usize]) -> Result<ArrayD<f32>> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("open wav at {path}"))?;
    let size = bounded_elements(shape)?;
    let mut samples = Vec::<f32>::new();
    for sample in reader.samples::<i16>().take(size) {
        samples.push(sample? as f32 / i16::MAX as f32);
    }
    let mut data = vec![0.0_f32; size];
    for (idx, sample) in samples.into_iter().enumerate().take(size) {
        data[idx] = sample;
    }
    ArrayD::from_shape_vec(IxDyn(shape), data).context("create audio tensor")
}

fn video_to_array(path: &str, spec: &InputSpec, shape: &[usize]) -> Result<ArrayD<f32>> {
    // Phase-1 fallback: interpret video path as image frame source.
    image_to_array(path, spec, shape)
}

fn should_run_model(model: &ModelRunner, inputs: &HashMap<String, InputValue>) -> bool {
    if let Some(when) = &model.when {
        return eval_condition(when, inputs);
    }
    if let Some(rules) = &model.rules {
        for rule in rules {
            if eval_condition(&rule.if_expr, inputs) {
                return rule.then.as_ref().and_then(|a| a.run).unwrap_or(true);
            }
            if let Some(otherwise) = &rule.otherwise {
                if let Some(run) = otherwise.run {
                    return run;
                }
            }
        }
    }
    true
}

pub fn is_visible(
    when: Option<&str>,
    rules: Option<&[ipxml_schema::RuleSpec]>,
    inputs: &HashMap<String, InputValue>,
) -> bool {
    if let Some(expr) = when {
        return eval_condition(expr, inputs);
    }
    if let Some(rules) = rules {
        for rule in rules {
            if eval_condition(&rule.if_expr, inputs) {
                return rule.then.as_ref().and_then(|a| a.visible).unwrap_or(true);
            }
            if let Some(otherwise) = &rule.otherwise {
                if let Some(visible) = otherwise.visible {
                    return visible;
                }
            }
        }
    }
    true
}

fn eval_condition(expr: &str, inputs: &HashMap<String, InputValue>) -> bool {
    let mut engine = Engine::new();
    engine.set_max_operations(10_000);
    let mut scope = Scope::new();
    for (id, value) in inputs {
        match value {
            InputValue::Bool(v) => {
                scope.push(id.as_str(), *v);
            }
            InputValue::Number(v) => {
                scope.push(id.as_str(), *v);
            }
            InputValue::Text(v)
            | InputValue::ImagePath(v)
            | InputValue::AudioPath(v)
            | InputValue::VideoPath(v)
            | InputValue::Choice(v) => {
                scope.push(id.as_str(), v.clone());
            }
            InputValue::NumberList(v) => {
                scope.push(id.as_str(), v.len() as i64);
            }
            InputValue::ImageBytes(data) => { scope.push(id.as_str(), data.len() as i64); }
            InputValue::Tensor { data, .. } => { scope.push(id.as_str(), data.len() as i64); }
            InputValue::Choices(v) => {
                scope.push(id.as_str(), v.len() as i64);
            }
        }
    }
    engine
        .eval_expression_with_scope::<bool>(&mut scope, expr)
        .unwrap_or(false)
}

fn image_to_array(path: &str, spec: &InputSpec, shape: &[usize]) -> Result<ArrayD<f32>> {
    let reader = image::io::Reader::open(path)?.with_guessed_format()?;
    decode_image(reader, spec, shape)
}

fn decode_image<R: std::io::BufRead + std::io::Seek>(mut reader: image::io::Reader<R>, spec: &InputSpec, shape: &[usize]) -> Result<ArrayD<f32>> {
    let mut limits = image::io::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(64 * 1024 * 1024);
    reader.limits(limits);
    let image = reader.decode().context("decode image")?;
    let (layout, channels, height, width) = resolve_image_layout(spec, shape, &image)?;
    bounded_elements(&[height as usize, width as usize, channels])?;
    if channels != 1 && channels != 3 { return Err(anyhow!("Only grayscale and RGB images are supported")); }
    // Do not silently resize to the model's final dimensions before an explicit
    // resize/crop sequence. The graph shape is validated after all transforms.
    let explicit_spatial = spec.preprocess.as_ref().is_some_and(|ops| ops.iter().any(|op| matches!(op, ipxml_schema::OpSpec::Resize { .. } | ipxml_schema::OpSpec::CenterCrop { .. })));
    let image = if explicit_spatial { image } else { resize_if_needed(image, height, width) };
    bounded_elements(&[image.height() as usize, image.width() as usize, channels])?;

    let array = match channels {
        1 => image_to_grayscale(&image),
        _ => image_to_rgb(&image),
    }?;

    let array = apply_normalize(spec.tensor.as_ref(), array)?;

    let array = if layout == "nhwc" {
        array.insert_axis(Axis(0)).into_dyn()
    } else {
        array
            .permuted_axes([2, 0, 1])
            .insert_axis(Axis(0))
            .into_dyn()
    };
    Ok(array)
}

fn resolve_image_layout(
    spec: &InputSpec,
    shape: &[usize],
    image: &DynamicImage,
) -> Result<(String, usize, u32, u32)> {
    let layout = spec
        .tensor
        .as_ref()
        .and_then(|tensor| tensor.layout.clone())
        .unwrap_or_else(|| infer_layout(shape).to_string());

    let (mut height, mut width, mut channels) = match shape.len() {
        4 if layout == "nhwc" => (shape[1], shape[2], shape[3]),
        4 => (shape[2], shape[3], shape[1]),
        3 => (shape[0], shape[1], shape[2]),
        _ => {
            let (w, h) = image.dimensions();
            (h as usize, w as usize, 3)
        }
    };

    if channels == 0 {
        channels = 3;
    }

    if height == 0 || width == 0 {
        let (w, h) = image.dimensions();
        height = h as usize;
        width = w as usize;
    }

    Ok((layout, channels, height as u32, width as u32))
}

fn infer_layout(shape: &[usize]) -> &'static str {
    if shape.len() == 4 {
        if shape[1] == 3 || shape[1] == 1 {
            "nchw"
        } else if shape[3] == 3 || shape[3] == 1 {
            "nhwc"
        } else {
            "nchw"
        }
    } else {
        "nchw"
    }
}

fn resize_if_needed(image: DynamicImage, height: u32, width: u32) -> DynamicImage {
    if height == 0 || width == 0 {
        return image;
    }
    let (w, h) = image.dimensions();
    if w == width && h == height {
        image
    } else {
        image.resize_exact(width, height, image::imageops::FilterType::Triangle)
    }
}

fn image_to_rgb(image: &DynamicImage) -> Result<Array3<f32>> {
    let rgb = image.to_rgb8();
    let (w, h) = rgb.dimensions();
    let data: Vec<f32> = rgb.into_raw().into_iter().map(|v| v as f32).collect();
    Array3::from_shape_vec((h as usize, w as usize, 3), data)
        .context("convert rgb image to ndarray")
}

fn image_to_grayscale(image: &DynamicImage) -> Result<Array3<f32>> {
    let gray = image.to_luma8();
    let (w, h) = gray.dimensions();
    let data: Vec<f32> = gray.into_raw().into_iter().map(|v| v as f32).collect();
    Array3::from_shape_vec((h as usize, w as usize, 1), data)
        .context("convert grayscale image to ndarray")
}

fn apply_normalize(tensor: Option<&TensorSpec>, mut array: Array3<f32>) -> Result<Array3<f32>> {
    let Some(normalize) = tensor.and_then(|spec| spec.normalize.clone()) else {
        return Ok(array);
    };

    if let Some(scale) = normalize.scale {
        array.mapv_inplace(|v| v * scale);
    }

    let mean = normalize.mean.unwrap_or_default();
    let std = normalize.std.unwrap_or_default();
    let channels = array.shape()[2];

    for c in 0..channels {
        let mean_val = mean.get(c).copied().unwrap_or(0.0);
        let std_val = std.get(c).copied().unwrap_or(1.0);
        let mut slice = array.index_axis_mut(Axis(2), c);
        slice.mapv_inplace(|v| (v - mean_val) / std_val);
    }

    Ok(array)
}

fn process_output_tensor(
    mut tensor: CoreTensor,
    spec: &OutputSpec,
    labels: Option<&Vec<String>>,
    inputs: &HashMap<String, InputValue>,
) -> Result<OutputValue> {
    if let Some(ops) = &spec.postprocess {
        let resolved = resolve_conditional_ops(ops, inputs);
        tensor = apply_ops(tensor, &resolved)?;
    }

    bounded_elements(tensor.shape())?;
    if tensor.data.iter().any(|v| !v.is_finite()) { return Err(anyhow!("Non-finite postprocessed output {}", spec.id)); }
    let decoded = decode_output(&tensor, spec.decode.as_ref())?;
    Ok(map_decoded_output(decoded, spec, labels))
}

fn resolve_conditional_ops(
    ops: &[ipxml_schema::OpSpec],
    inputs: &HashMap<String, InputValue>,
) -> Vec<ipxml_schema::OpSpec> {
    let mut out = Vec::new();
    for op in ops {
        match op {
            ipxml_schema::OpSpec::ApplyIf {
                when,
                rules,
                then_ops,
                otherwise,
            } => {
                let mut should_then = true;
                if let Some(expr) = when {
                    should_then = eval_condition(expr, inputs);
                } else if let Some(rules) = rules {
                    for rule in rules {
                        if eval_condition(&rule.if_expr, inputs) {
                            should_then = rule.then.as_ref().and_then(|a| a.run).unwrap_or(true);
                            break;
                        } else if let Some(otherwise_action) = &rule.otherwise {
                            if let Some(run) = otherwise_action.run {
                                should_then = run;
                                break;
                            }
                        }
                    }
                }
                if should_then {
                    out.extend(resolve_conditional_ops(then_ops, inputs));
                } else if let Some(otherwise_ops) = otherwise {
                    out.extend(resolve_conditional_ops(otherwise_ops, inputs));
                }
            }
            _ => out.push(op.clone()),
        }
    }
    out
}

#[derive(Debug)]
enum DecodedOutput {
    Tensor(CoreTensor),
    Index(usize),
    Scores(Vec<(usize, f32)>),
}

fn extract_output_tensor_ref(output: &ort::value::ValueRef<'_>) -> Result<CoreTensor> {
    if let Ok(array) = output.try_extract_array::<f32>() {
        return Ok(CoreTensor::new(array.to_owned()));
    }
    if let Ok(array) = output.try_extract_array::<f64>() {
        let data = array.mapv(|v| v as f32).to_owned();
        return Ok(CoreTensor::new(data.into_dyn()));
    }
    if let Ok(array) = output.try_extract_array::<i64>() {
        let data = array.mapv(|v| v as f32).to_owned();
        return Ok(CoreTensor::new(data.into_dyn()));
    }

    Err(anyhow!("Unsupported output value type"))
}

fn decode_output(tensor: &CoreTensor, decode: Option<&DecodeSpec>) -> Result<DecodedOutput> {
    match decode.unwrap_or(&DecodeSpec::Identity) {
        DecodeSpec::Identity => Ok(DecodedOutput::Tensor(tensor.clone())),
        DecodeSpec::Softmax { axis } => {
            let result = softmax(tensor, *axis)?;
            Ok(DecodedOutput::Tensor(result))
        }
        DecodeSpec::ArgMax { axis } => {
            let result = argmax(tensor, *axis)?;
            if result.data.len() == 1 {
                let idx = result.data.iter().next().copied().unwrap_or(0.0) as usize;
                Ok(DecodedOutput::Index(idx))
            } else {
                Ok(DecodedOutput::Tensor(result))
            }
        }
        DecodeSpec::TopK { k, axis } => {
            if let Ok(scores) = topk_indices(tensor, *k, *axis, true) {
                Ok(DecodedOutput::Scores(scores))
            } else {
                let values = topk_values(tensor, *k, *axis, true)?;
                Ok(DecodedOutput::Tensor(values))
            }
        }
    }
}

fn map_decoded_output(
    decoded: DecodedOutput,
    spec: &OutputSpec,
    labels: Option<&Vec<String>>,
) -> OutputValue {
    match decoded {
        DecodedOutput::Index(index) => {
            if let Some(labels) = labels {
                let label = labels
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("class_{index}"));
                OutputValue::ClassScores(vec![(label, 1.0)])
            } else {
                OutputValue::Text(format!("Index: {index}"))
            }
        }
        DecodedOutput::Scores(scores) => {
            if let Some(labels) = labels {
                let mapped = scores
                    .into_iter()
                    .map(|(idx, score)| {
                        let label = labels
                            .get(idx)
                            .cloned()
                            .unwrap_or_else(|| format!("class_{idx}"));
                        (label, score)
                    })
                    .collect();
                OutputValue::ClassScores(mapped)
            } else {
                let formatted = scores
                    .into_iter()
                    .map(|(idx, score)| format!("{idx}: {score:.4}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                OutputValue::Text(format!("TopK: [{formatted}]"))
            }
        }
        DecodedOutput::Tensor(tensor) => tensor_to_output(&tensor, spec, labels),
    }
}

fn tensor_to_output(
    tensor: &CoreTensor,
    spec: &OutputSpec,
    labels: Option<&Vec<String>>,
) -> OutputValue {
    let kind = spec.kind.trim().to_ascii_lowercase();
    if kind == "tensor" {
        return OutputValue::Tensor { shape: tensor.shape().to_vec(), data: tensor.data.iter().copied().collect() };
    }
    if matches!(kind.as_str(), "number" | "float" | "int" | "integer") && tensor.data.len() == 1 {
        let value = tensor.data.iter().next().copied().unwrap_or(0.0);
        return OutputValue::Number(value as f64);
    }

    if let Some(labels) = labels {
        if let Some(scores) = tensor_to_scores(tensor, labels) {
            return OutputValue::ClassScores(scores);
        }
    }

    let values: Vec<f32> = tensor.data.iter().copied().collect();
    let formatted = format_values(&values, 32);
    OutputValue::Text(format!(
        "Tensor shape {:?}: {}",
        tensor.data.shape(),
        formatted
    ))
}

fn tensor_to_scores(tensor: &CoreTensor, labels: &[String]) -> Option<Vec<(String, f32)>> {
    let shape = tensor.data.shape();
    let values: Vec<f32> = tensor.data.iter().copied().collect();
    if values.len() != labels.len()
        && !(shape.len() == 2 && shape[0] == 1 && shape[1] == labels.len())
    {
        return None;
    }

    let mut pairs = labels
        .iter()
        .cloned()
        .zip(values.into_iter())
        .collect::<Vec<_>>();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    Some(pairs)
}

fn format_values(values: &[f32], max_values: usize) -> String {
    if values.is_empty() {
        return "[]".to_string();
    }
    let take = values.len().min(max_values);
    let mut parts = Vec::with_capacity(take);
    for v in values.iter().take(take) {
        parts.push(format!("{v:.4}"));
    }
    if values.len() > max_values {
        parts.push(format!("... ({} total)", values.len()));
    }
    format!("[{}]", parts.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ipxml_schema::OpSpec;

    fn base_output_spec(kind: &str) -> OutputSpec {
        OutputSpec {
            id: "out".to_string(),
            label: "Output".to_string(),
            kind: kind.to_string(),
            media: None,
            when: None,
            rules: None,
            tensor: None,
            source: None,
            model: None,
            postprocess: None,
            labels: None,
            decode: None,
        }
    }

    #[test]
    fn decode_topk_with_labels() {
        let data = ArrayD::from_shape_vec(IxDyn(&[1, 4]), vec![0.1, 0.7, 0.2, 0.5]).unwrap();
        let tensor = CoreTensor::new(data);
        let decoded = decode_output(
            &tensor,
            Some(&DecodeSpec::TopK {
                k: 2,
                axis: Some(1),
            }),
        )
        .unwrap();
        let labels = vec![
            "zero".to_string(),
            "one".to_string(),
            "two".to_string(),
            "three".to_string(),
        ];
        let spec = base_output_spec("scores");
        let output = map_decoded_output(decoded, &spec, Some(&labels));
        match output {
            OutputValue::ClassScores(scores) => {
                assert_eq!(scores.len(), 2);
                assert_eq!(scores[0].0, "one");
            }
            _ => panic!("expected class scores"),
        }
    }

    #[test]
    fn postprocess_pipeline_runs() {
        let data = ArrayD::from_shape_vec(IxDyn(&[1, 2]), vec![1.0, 2.0]).unwrap();
        let tensor = CoreTensor::new(data);
        let ops = vec![
            OpSpec::Scale { factor: 2.0 },
            OpSpec::Add {
                value: Some(1.0),
                tensor: None,
            },
        ];
        let processed = apply_ops(tensor, &ops).unwrap();
        let spec = base_output_spec("text");
        let output = tensor_to_output(&processed, &spec, None);
        match output {
            OutputValue::Text(text) => {
                assert!(text.contains("Tensor shape"));
            }
            _ => panic!("expected text output"),
        }
    }
}
