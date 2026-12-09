//! Explicit, opt-in recipe language. All values and loop state are request-local.
use std::{collections::{BTreeMap, HashMap, HashSet}, fs::File, io::Read, path::{Path, PathBuf}, time::{Duration, Instant}};
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use ndarray::{ArrayD, IxDyn, Axis};
use ort::{session::{Session, builder::GraphOptimizationLevel}, value::{DynValue, Tensor}};
use ipxcs_core::{Tensor as CoreTensor, apply_ops};
use ipxml_schema::OpSpec;
use rand::{Rng, SeedableRng, rngs::StdRng};

pub mod continuous;

const MAX_VALUES: usize = 256;
const DEFAULT_HOST_BYTES: usize = 256 * 1024 * 1024;
const MAX_BYTES: usize = if usize::BITS >= 64 { (8u64 * 1024 * 1024 * 1024) as usize } else { 1024 * 1024 * 1024 };
const MAX_NATIVE_ELEMENTS: usize = 512 * 1024 * 1024;
const MAX_STEPS: usize = 4096;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub name: String,
    pub recipe_version: u32,
    pub models: BTreeMap<String, Graph>,
    pub inputs: BTreeMap<String, Input>,
    pub pipeline: Vec<Step>,
    pub outputs: BTreeMap<String, String>,
    #[serde(default)]
    pub advanced: bool,
    #[serde(default)]
    pub limits: Limits,
    #[serde(default)]
    pub repository: Option<Repository>,
    /// Opt-in last-use reclamation for straight-line recipes.
    #[serde(default)]
    pub reclaim_unused: bool,
    /// Explicit opt-in for stateless single-graph automatic batching.
    #[serde(default)]
    pub batchable: bool,
    /// Opt-in shape-compatible continuous autoregressive batching.
    #[serde(default)]
    pub continuous_batchable: bool,
    /// Fuse consecutive scalar elementwise operations without reordering arithmetic.
    #[serde(default)]
    pub fuse_elementwise: bool,
    /// Reject statically known graph/operation type and shape mismatches.
    #[serde(default)]
    pub strict_types: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Repository {
    pub id: String,
    pub revision: String,
    pub files: Vec<String>,
    #[serde(default)]
    pub sha256: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Graph {
    pub path: String,
    #[serde(default)]
    pub execution: Option<Execution>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Execution {
    pub intra_threads: Option<usize>,
    pub inter_threads: Option<usize>,
    pub parallel: Option<bool>,
    pub memory_pattern: Option<bool>,
    pub deterministic: Option<bool>,
    pub intra_spinning: Option<bool>,
    pub inter_spinning: Option<bool>,
    pub optimization: Option<Optimization>,
    pub dimensions: BTreeMap<String, i64>,
    pub provider: Option<Provider>,
    pub device_id: Option<i32>,
    pub cpu_fallback: Option<bool>,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Optimization { Disabled, Basic, Extended, All }

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider { Cpu, Cuda, Tensorrt }

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Limits { pub steps: usize, pub timeout_ms: u64, pub state_bytes: usize }

impl Default for Limits {
    fn default() -> Self { Self { steps: 1024, timeout_ms: 30_000, state_bytes: 128 * 1024 * 1024 } }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    #[serde(rename = "type")]
    pub dtype: DType,
    pub shape: Option<Vec<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DType { Float32, Float64, Float16, Bfloat16, Int64, Int32, Int8, Uint8, Bool, String, Bytes, Messages }

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Step {
    Constant { output: String, value: Value, dtype: DType, shape: Option<Vec<usize>> },
    Copy { source: String, output: String },
    Drop { source: String },
    Emit { source: String, name: String },
    Infer { model: String, inputs: BTreeMap<String, String>, outputs: BTreeMap<String, String> },
    Parallel { graphs: Vec<Invocation> },
    /// Explicit ORT I/O binding. Outputs can remain on an accelerator.
    BoundInfer { model: String, inputs: BTreeMap<String,String>, outputs: BTreeMap<String,BoundOutput> },
    /// Standard single-sequence cached autoregressive decoding. Model-specific
    /// prefill and initial state are expressed as preceding recipe steps.
    Generate { model: String, token_input: String, initial_token: String, logits: String,
        cache: BTreeMap<String, CacheBinding>, #[serde(default)] inputs: BTreeMap<String,String>,
        attention: Option<AttentionBinding>, position: Option<PositionBinding>,
        max_new_tokens: usize, #[serde(default)] eos: Vec<i64>, output: String,
        #[serde(default)] temperature: f32, top_k: Option<usize>, top_p: Option<f32>,
        emit: Option<String>, #[serde(default)] include_initial: bool },
    /// Derive decoder attention and next position from a single prompt mask.
    SequenceMeta { mask: String, attention: String, position: String },
    /// Structured ranked class output, optionally mapping IDs to labels.
    Classify { source:String, output:String, #[serde(default="default_top_k")] top_k:usize, #[serde(default)] softmax:bool, labels:Option<Vec<String>> },
    ImageEncode { source:String, output:String, #[serde(default)] layout:ImageLayout, #[serde(default)] color:ImageColor, min:f32, max:f32 },
    AudioEncode { source:String, output:String, sample_rate:u32 },
    Transform { source: String, output: String, operations: Vec<OpSpec> },
    Cast { source: String, output: String, dtype: DType },
    Reshape { source: String, output: String, shape: Vec<usize> },
    Concat { sources: Vec<String>, output: String, axis: usize },
    Binary { left: String, right: String, output: String, operator: Binary },
    IntBinary { left:String,right:String,output:String,operator:Binary },
    Compare { left:String,right:String,output:String,operator:Comparison },
    Range { start:String,stop:String,step:i64,output:String },
    Gather { source:String,indices:String,axis:usize,output:String },
    Matmul { left:String,right:String,output:String },
    ReshapeFrom { source:String,shape:String,output:String },
    FillFrom { shape:String,output:String,dtype:DType,value:Value },
    DdimFrom { sample:String,prediction:String,output:String,alpha:String,previous_alpha:String,#[serde(default)] prediction_type:PredictionType },
    Fill { output: String, dtype: DType, shape: Vec<usize>, value: Value },
    ShapeOf { source: String, output: String },
    Slice { source: String, output: String, axis: usize, start: usize, end: usize },
    Alias { source: String, output: String },
    MaskedMean { source: String, mask: String, output: String },
    ImageDecode { source: String, output: String, width: usize, height: usize, #[serde(default)] layout: ImageLayout, #[serde(default)] color: ImageColor, #[serde(default)] filter: ImageFilter },
    AudioDecode { source: String, output: String, sample_rate: Option<u32> },
    ImageProcessor { source: String, output: String, config: String },
    PadOrTrim { source: String, output: String, axis: usize, length: usize, #[serde(default)] value: f32 },
    Stft { source: String, output: String, fft_size: usize, hop: usize, #[serde(default)] center: bool },
    Mel { source: String, output: String, sample_rate: u32, fft_size: usize, bands: usize, #[serde(default)] min_hz: f32, max_hz: Option<f32>, #[serde(default)] slaney: bool },
    LogMel { source: String, output: String, #[serde(default = "default_floor")] floor: f32, dynamic_range: Option<f32>, #[serde(default)] whisper_scale: bool },
    Noise { output: String, shape: Vec<usize> },
    Guidance { unconditioned: String, conditioned: String, output: String, scale: f32 },
    Ddim { sample: String, prediction: String, output: String, alpha: f32, previous_alpha: f32, #[serde(default)] prediction_type: PredictionType },
    /// Explicit chat formatting without arbitrary code or templates.
    FormatChat { source: String, output: String, format: ChatFormat, #[serde(default)] generation_prompt: bool },
    Nms { boxes: String, scores: String, output: String, iou_threshold: f32, score_threshold: f32, max_output: usize },
    Tokenize { source: String, pair: Option<String>, tokenizer: String, output: String, mask: String, token_type_ids: Option<String>, max_length: usize, #[serde(default)] pad_to_max: bool, pad_token: Option<String>, #[serde(default = "yes")] special_tokens: bool },
    Decode { source: String, tokenizer: String, output: String },
    Sample { source: String, output: String, #[serde(default)] temperature: f32, top_k: Option<usize>, top_p: Option<f32> },
    Repeat { count: usize, #[serde(default)] until: Option<Condition>, index:Option<String>, steps: Vec<Step> },
    If { condition: Condition, then: Vec<Step>, #[serde(default)] otherwise: Vec<Step> },
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Invocation {
    pub model: String,
    pub inputs: BTreeMap<String, String>,
    pub outputs: BTreeMap<String, String>,
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CacheBinding { pub initial: String, pub present: String }
#[derive(Debug,Clone,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct BoundOutput { pub slot:String, #[serde(default)] pub device:OutputDevice, pub device_id:Option<i32> }
#[derive(Debug,Clone,Copy,Default,Deserialize,Serialize)]
#[serde(rename_all="snake_case")]
pub enum OutputDevice { #[default] Cpu, Cuda }
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AttentionBinding { pub input: String, pub initial: String }
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PositionBinding { pub input: String, pub start: String }
fn yes() -> bool { true }
fn default_top_k()->usize { 5 }
fn default_floor()->f32 { 1e-10 }
#[derive(Debug,Clone,Copy,Default,Deserialize,Serialize)]
#[serde(rename_all="snake_case")]
pub enum PredictionType { #[default] Epsilon, Sample, VPrediction }
#[derive(Debug,Clone,Copy,Deserialize,Serialize)]
#[serde(rename_all="snake_case")]
pub enum ChatFormat { Chatml, Llama3 }
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Binary { Add, Sub, Mul, Div, Min, Max }
#[derive(Debug,Clone,Copy,Deserialize,Serialize)]
#[serde(rename_all="snake_case")]
pub enum Comparison { Eq,Ne,Lt,Le,Gt,Ge }
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageLayout { #[default] Nchw, Nhwc }
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageColor { #[default] Rgb, Grayscale }
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageFilter { Nearest, #[default] Triangle, CatmullRom, Lanczos3 }

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Condition { pub source: String, pub equals: i64 }

/// Native typed, request-local values. Graph outputs are retained as native ORT
/// values until an operation actually requires CPU materialization.
enum Slot { Json(std::sync::Arc<Value>), Tensor(std::sync::Arc<DynValue>), DeviceTensor(std::sync::Arc<DynValue>), Text(String), Bytes(std::sync::Arc<Vec<u8>>), Messages(std::sync::Arc<Vec<super::processors::Message>>) }

impl Slot {
    fn native(value: DynValue) -> Self { Self::Tensor(std::sync::Arc::new(value)) }
    fn bytes(&self) -> Result<usize> {
        match self {
            Self::Text(s) => Ok(s.len()),
            Self::Json(v) => Ok(serde_json::to_vec(v.as_ref())?.len()),
            Self::Bytes(b) => Ok(b.len()),
            Self::Messages(m) => Ok(m.iter().map(|m|m.role.len()+m.content.len()).sum()),
            Self::Tensor(t) | Self::DeviceTensor(t) => {
                use ort::value::ValueType;
                let ValueType::Tensor { shape, .. } = t.dtype() else { bail!("Only dense tensors are supported") };
                let n = dims(shape)?;
                // Conservative upper bound for supported numeric element widths.
                Ok(n.checked_mul(8).context("Tensor byte overflow")?)
            }
        }
    }
    fn tensor(&self) -> Result<&DynValue> { match self { Self::Tensor(t) | Self::DeviceTensor(t) => Ok(t), _ => bail!("Expected tensor") } }
    fn cpu_tensor(&self)->Result<&DynValue> {
        match self {Self::Tensor(t)=>Ok(t),Self::DeviceTensor(_)=>bail!("Device tensor requires an explicit CPU-bound graph output before host operations"),_=>bail!("Expected tensor")}
    }
    fn text(&self) -> Result<&str> { match self { Self::Text(s) => Ok(s), _ => bail!("Expected text") } }
    fn binary(&self) -> Result<&[u8]> { match self { Self::Bytes(b) => Ok(b.as_slice()), _ => bail!("Expected bytes") } }
}

fn dims(shape: &[i64]) -> Result<usize> {
    let shape = shape.iter().map(|&x| usize::try_from(x).context("Invalid concrete dimension")).collect::<Result<Vec<_>>>()?;
    // Empty sequence/cache tensors are useful; enforce rank and size regardless.
    ensure!(shape.len() <= 8 && shape.iter().all(|&d| d <= MAX_NATIVE_ELEMENTS), "Tensor dimensions exceed limits");
    let n = shape.iter().try_fold(1usize, |a,b| a.checked_mul(*b)).context("Shape overflow")?;
    ensure!(n <= MAX_NATIVE_ELEMENTS, "Native tensor element limit");
    Ok(n)
}
fn check_shape(shape: &[usize]) -> Result<usize> {
    let n = dims(&shape.iter().map(|&x| i64::try_from(x).context("Dimension overflow")).collect::<Result<Vec<_>>>()?)?;
    ensure!(n <= crate::MAX_TENSOR_ELEMENTS, "CPU tensor operation element limit");
    Ok(n)
}
fn array_data<'a>(value: &'a Value, shape: Option<&[usize]>) -> Result<(Vec<usize>, Vec<&'a Value>)> {
    if let Some(obj) = value.as_object() {
        ensure!(obj.keys().all(|k| ["shape","data","dtype"].contains(&k.as_str())), "Invalid tensor object");
        let dims: Vec<usize> = serde_json::from_value(obj.get("shape").context("Missing shape")?.clone())?;
        if let Some(s) = shape { ensure!(s.len() == dims.len() && s.iter().zip(&dims).all(|(&a,&b)| a == 0 || a == b), "Input shape mismatch"); }
        let data = obj.get("data").and_then(Value::as_array).context("Missing data")?;
        ensure!(check_shape(&dims)? == data.len(), "Shape/data length mismatch");
        return Ok((dims, data.iter().collect()));
    }
    let data = if let Some(a) = value.as_array() { a.iter().collect::<Vec<_>>() } else { vec![value] };
    let shape = shape.map(|s| s.to_vec()).unwrap_or_else(|| if value.is_array() { vec![data.len()] } else { vec![] });
    ensure!(check_shape(&shape)? == data.len(), "Shape/data length mismatch; supply explicit dynamic shape");
    Ok((shape, data))
}

fn make_tensor(dtype: DType, value: &Value, shape: Option<&[usize]>) -> Result<Slot> {
    if dtype == DType::Messages {
        let messages:Vec<super::processors::Message>=serde_json::from_value(value.clone())?;
        super::processors::validate_messages(&messages)?;
        return Ok(Slot::Messages(std::sync::Arc::new(messages)));
    }
    if dtype == DType::Bytes {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let encoded = value.as_str().or_else(|| value.as_object().filter(|o| o.len()==1).and_then(|o| o.get("base64")).and_then(Value::as_str)).context("Expected base64 bytes")?;
        ensure!(encoded.len() <= 12 * 1024 * 1024, "Encoded bytes exceed limit");
        let bytes = STANDARD.decode(encoded)?;
        ensure!(!bytes.is_empty() && bytes.len() <= 8 * 1024 * 1024, "Bytes exceed limit or are empty");
        return Ok(Slot::Bytes(std::sync::Arc::new(bytes)));
    }
    if dtype == DType::String {
        let s = value.as_str().context("Expected string")?;
        ensure!(s.len() <= 1024 * 1024, "String exceeds byte limit");
        return Ok(Slot::Text(s.into()));
    }
    if let Some(declared) = value.get("dtype") {
        ensure!(serde_json::to_value(dtype)? == *declared, "Tensor dtype mismatch");
    }
    let (shape, data) = array_data(value, shape)?;
    macro_rules! tensor {
        ($ty:ty, $convert:expr) => {{
            let vals = data.iter().map(|v| ($convert)(v)).collect::<Result<Vec<$ty>>>()?;
            Slot::native(Tensor::from_array((shape, vals))?.into_dyn())
        }};
    }
    Ok(match dtype {
        DType::Float32 => tensor!(f32, |v: &Value| { let x = v.as_f64().context("Expected number")? as f32; ensure!(x.is_finite(), "Non-finite float32"); Ok(x) }),
        DType::Float64 => tensor!(f64, |v: &Value| v.as_f64().filter(|v| v.is_finite()).context("Expected finite number")),
        DType::Float16 => tensor!(half::f16, |v: &Value| { let x = half::f16::from_f64(v.as_f64().context("Expected number")?); ensure!(x.is_finite(), "Non-finite float16"); Ok(x) }),
        DType::Bfloat16 => tensor!(half::bf16, |v: &Value| { let x = half::bf16::from_f64(v.as_f64().context("Expected number")?); ensure!(x.is_finite(), "Non-finite bfloat16"); Ok(x) }),
        DType::Int64 => tensor!(i64, |v: &Value| v.as_i64().context("Expected int64")),
        DType::Int32 => tensor!(i32, |v: &Value| Ok(i32::try_from(v.as_i64().context("Expected int32")?)?)),
        DType::Int8 => tensor!(i8, |v: &Value| Ok(i8::try_from(v.as_i64().context("Expected int8")?)?)),
        DType::Uint8 => tensor!(u8, |v: &Value| Ok(u8::try_from(v.as_u64().context("Expected uint8")?)?)),
        DType::Bool => tensor!(bool, |v: &Value| v.as_bool().context("Expected bool")),
        DType::String | DType::Bytes | DType::Messages => unreachable!(),
    })
}

fn export(slot: &Slot) -> Result<Value> {
    let t = match slot {
        Slot::Text(s) => return Ok(json!(s)),
        Slot::Json(v) => return Ok(v.as_ref().clone()),
        Slot::Bytes(_) | Slot::Messages(_) => bail!("Non-tensor input must be explicitly processed before export"),
        Slot::DeviceTensor(_) => bail!("Device-resident tensor must be transferred to CPU before export"),
        Slot::Tensor(t) => t
    };
    ensure!(slot.bytes()? <= 64 * 1024 * 1024,"Tensor too large for JSON export; retain it in native state");
    macro_rules! extract {
        ($ty:ty, $name:literal) => {
            if let Ok((shape, data)) = t.try_extract_tensor::<$ty>() {
                dims(shape)?;
                return Ok(json!({"dtype": $name, "shape": shape.to_vec(), "data": data}));
            }
        };
    }
    if let Ok((shape, data)) = t.try_extract_tensor::<f32>() {
        dims(shape)?; ensure!(data.iter().all(|x| x.is_finite()), "Non-finite float output");
        return Ok(json!({"dtype":"float32","shape":shape.to_vec(),"data":data}));
    }
    if let Ok((shape, data)) = t.try_extract_tensor::<f64>() {
        dims(shape)?; ensure!(data.iter().all(|x| x.is_finite()), "Non-finite float output");
        return Ok(json!({"dtype":"float64","shape":shape.to_vec(),"data":data}));
    }
    if let Ok((shape,data)) = t.try_extract_tensor::<half::f16>() {
        dims(shape)?; ensure!(data.iter().all(|x| x.is_finite()), "Non-finite float16");
        return Ok(json!({"dtype":"float16","shape":shape.to_vec(),"data":data.iter().map(|x| x.to_f32()).collect::<Vec<_>>()}));
    }
    if let Ok((shape,data)) = t.try_extract_tensor::<half::bf16>() {
        dims(shape)?; ensure!(data.iter().all(|x| x.is_finite()), "Non-finite bfloat16");
        return Ok(json!({"dtype":"bfloat16","shape":shape.to_vec(),"data":data.iter().map(|x| x.to_f32()).collect::<Vec<_>>()}));
    }
    extract!(i64, "int64"); extract!(i32, "int32"); extract!(i8, "int8"); extract!(u8, "uint8"); extract!(bool, "bool");
    bail!("Unsupported output tensor dtype")
}

fn get<'a>(state: &'a HashMap<String, Slot>, name: &str) -> Result<&'a Slot> {
    state.get(name).with_context(|| format!("Unknown value {name}"))
}

fn put(state: &mut HashMap<String, Slot>, name: &str, slot: Slot, limit: usize) -> Result<()> {
    ensure!(!name.is_empty() && name.len() <= 128, "Invalid slot name");
    let mut seen = HashSet::new();
    let total = std::iter::once(&slot).chain(state.iter().filter(|(k,_)| k.as_str()!=name).map(|(_,v)|v)).try_fold(0usize, |a,v| {
        let id = match v { Slot::Tensor(t)|Slot::DeviceTensor(t)=>Some(std::sync::Arc::as_ptr(t) as usize), Slot::Bytes(b)=>Some(std::sync::Arc::as_ptr(b) as usize), Slot::Messages(m)=>Some(std::sync::Arc::as_ptr(m) as usize), Slot::Json(v)=>Some(std::sync::Arc::as_ptr(v) as usize), Slot::Text(_)=>None };
        if id.is_some_and(|id| !seen.insert(id)) { return Ok(a); }
        a.checked_add(v.bytes()?).context("State byte overflow")
    })?;
    ensure!(total <= limit && (state.contains_key(name) || state.len() < MAX_VALUES), "Recipe state limit");
    state.insert(name.to_owned(), slot);
    Ok(())
}
fn float_array(slot: &Slot) -> Result<ArrayD<f32>> {
    let t = slot.cpu_tensor()?;
    let (shape, data) = t.try_extract_tensor::<f32>().context("Operation requires float32; use explicit cast")?;
    ensure!(dims(shape)? <= crate::MAX_TENSOR_ELEMENTS,"CPU materialization limit");
    let shape = shape.iter().map(|&x| x as usize).collect::<Vec<_>>();
    Ok(ArrayD::from_shape_vec(IxDyn(&shape), data.to_vec())?)
}
fn from_float(data: ArrayD<f32>) -> Result<Slot> {
    check_shape(data.shape())?;
    ensure!(data.iter().all(|x| x.is_finite()), "Non-finite transform");
    Ok(Slot::native(Tensor::from_array(data)?.into_dyn()))
}
fn int_scalar(slot: &Slot) -> Result<i64> {
    let (_, data) = slot.cpu_tensor()?.try_extract_tensor::<i64>().context("Condition requires int64")?;
    ensure!(data.len() == 1, "Condition requires one element");
    Ok(data[0])
}
fn condition(state: &HashMap<String, Slot>, c: &Condition) -> Result<bool> { Ok(int_scalar(get(state,&c.source)?)? == c.equals) }

fn local_file(root: &Path, relative: &str) -> Result<PathBuf> {
    ipxml_schema::validate_relative_path(relative).map_err(anyhow::Error::msg)?;
    let p = root.join(relative).canonicalize().with_context(|| format!("Resolve artifact {relative}"))?;
    ensure!(p.starts_with(root) && p.is_file(), "Artifact outside root or not regular file");
    Ok(p)
}

fn read_bounded(path: &Path, limit: u64) -> Result<String> {
    let mut s = String::new();
    File::open(path)?.take(limit + 1).read_to_string(&mut s)?;
    ensure!(s.len() as u64 <= limit, "Artifact exceeds read limit");
    Ok(s)
}

pub fn read_recipe(path: &Path) -> Result<Recipe> {
    let recipe: Recipe = serde_yaml::from_str(&read_bounded(path, 1024 * 1024)?)?;
    recipe.validate()?;
    Ok(recipe)
}

impl Recipe {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.recipe_version == 1 && !self.name.trim().is_empty(), "Unsupported or unnamed recipe");
        ensure!(!self.models.is_empty() && self.models.len() <= 32 && !self.inputs.is_empty() && !self.outputs.is_empty(), "Invalid graph/input/output count");
        ensure!(self.inputs.len() <= MAX_VALUES && self.outputs.len() <= MAX_VALUES, "Too many inputs or outputs");
        ensure!((1..=MAX_STEPS).contains(&self.limits.steps) && (1..=120_000).contains(&self.limits.timeout_ms) &&
            (1..=MAX_BYTES).contains(&self.limits.state_bytes), "Invalid recipe limits");
        for graph in self.models.values() {
            ipxml_schema::validate_relative_path(&graph.path).map_err(anyhow::Error::msg)?;
            ensure!(self.advanced || graph.execution.is_none(), "Graph execution overrides require advanced: true");
        }
        if let Some(repo) = &self.repository {
            ensure!(repo.id.split('/').count() == 2 && repo.id.split('/').all(|s| !s.is_empty() && s != "." && s != ".." && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))), "Invalid Hugging Face repository id");
            ensure!(repo.revision.len() == 40 && repo.revision.bytes().all(|b| b.is_ascii_hexdigit()), "Repository revision must be an immutable commit SHA");
            ensure!(!repo.files.is_empty() && repo.files.len() <= 1024, "Invalid artifact file list");
            let mut seen = HashSet::new();
            for file in &repo.files { ipxml_schema::validate_relative_path(file).map_err(anyhow::Error::msg)?; ensure!(seen.insert(file), "Duplicate artifact path"); }
            ensure!(self.models.values().all(|g| seen.contains(&g.path)), "All graph files must be declared in repository.files");
            verify_tokenizer_files(&self.pipeline,&seen)?;
            for (file, hash) in &repo.sha256 {
                ensure!(seen.contains(file) && hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()), "Invalid artifact hash");
            }
        }
        let mut n = 0;
        validate_steps(&self.pipeline, self, 0, &mut n)?;
        super::plan::compile(self)?;
        if self.batchable { super::batch::validate(self)?; }
        if self.continuous_batchable { continuous::validate(self)?; }
        ensure!(self.advanced||!self.fuse_elementwise,"Elementwise fusion requires advanced mode");
        Ok(())
    }
}

fn validate_steps(steps: &[Step], recipe: &Recipe, depth: usize, n: &mut usize) -> Result<()> {
    ensure!(depth <= 8, "Nested execution limit");
    for step in steps {
        *n += 1; ensure!(*n <= MAX_STEPS, "Too many declared steps");
        match step {
            Step::Infer { model, inputs, outputs } => {
                ensure!(recipe.models.contains_key(model) && !inputs.is_empty() && !outputs.is_empty(), "Invalid graph invocation");
                ensure!(outputs.values().collect::<HashSet<_>>().len() == outputs.len(), "Duplicate graph output slots");
            }
            Step::BoundInfer{model,inputs,outputs}=>{
                ensure!(recipe.advanced&&recipe.models.contains_key(model)&&!inputs.is_empty()&&!outputs.is_empty(),"Bound inference requires advanced mode and a declared graph");
                let mut seen=HashSet::new();
                let opts=recipe.models[model].execution.as_ref();
                for out in outputs.values(){
                    ensure!(seen.insert(&out.slot),"Duplicate bound output slot");
                    match out.device{
                        OutputDevice::Cpu=>ensure!(out.device_id.unwrap_or(0)==0,"CPU device id must be zero"),
                        OutputDevice::Cuda=>{
                            ensure!(opts.is_some_and(|o|matches!(o.provider,Some(Provider::Cuda|Provider::Tensorrt))&&o.device_id.unwrap_or(0)==out.device_id.unwrap_or(0)),"CUDA binding must match the graph execution device");
                            ensure!(cfg!(feature="cuda"),"Runtime lacks CUDA support");
                        }
                    }
                }
            }
            Step::Generate { model, token_input, logits, cache, inputs, attention, position, max_new_tokens, eos, .. } => {
                ensure!(recipe.models.contains_key(model) && (1..=2048).contains(max_new_tokens) && *max_new_tokens<=recipe.limits.steps,"Invalid generation model or token limit");
                ensure!(!token_input.is_empty() && !logits.is_empty() && cache.len()<=128 && eos.len()<=64,"Invalid decoder mapping");
                let mut names=HashSet::from([token_input.as_str()]);
                for name in cache.keys().chain(inputs.keys()) { ensure!(names.insert(name),"Duplicate decoder input"); }
                if let Some(a)=attention { ensure!(names.insert(&a.input),"Duplicate attention input"); }
                if let Some(p)=position { ensure!(names.insert(&p.input),"Duplicate position input"); }
                let mut present=HashSet::from([logits.as_str()]);
                for c in cache.values() { ensure!(present.insert(&c.present),"Duplicate cache output"); }
            }
            Step::Parallel { graphs } => {
                ensure!(recipe.advanced && (2..=8).contains(&graphs.len()), "Parallel requires advanced mode and 2..=8 graphs");
                let mut models = HashSet::new(); let mut dests = HashSet::new();
                for graph in graphs {
                    ensure!(recipe.models.contains_key(&graph.model) && models.insert(&graph.model) && !graph.inputs.is_empty() && !graph.outputs.is_empty(),"Invalid or repeated parallel graph");
                    for dest in graph.outputs.values() { ensure!(dests.insert(dest),"Duplicate parallel output"); }
                }
                ensure!(graphs.iter().flat_map(|g|g.inputs.values()).all(|src| !dests.contains(src)),"Parallel graphs must not read each other's outputs");
            }
            Step::Repeat { count, steps, .. } => { ensure!(recipe.advanced && *count > 0 && *count <= recipe.limits.steps, "Repeat requires advanced mode and bounded count"); validate_steps(steps, recipe, depth + 1, n)?; }
            Step::If { then, otherwise, .. } => { ensure!(recipe.advanced, "If requires advanced mode"); validate_steps(then, recipe, depth + 1, n)?; validate_steps(otherwise, recipe, depth + 1, n)?; }
            Step::IntBinary{..}|Step::Compare{..}|Step::Range{..}|Step::Gather{..}|Step::Matmul{..}|Step::ReshapeFrom{..}|Step::FillFrom{..}|Step::DdimFrom{..}|Step::Emit { .. } | Step::Drop { .. } | Step::Cast { .. } | Step::Reshape { .. } | Step::Concat { .. } | Step::Sample { .. } | Step::Binary { .. } | Step::Fill { .. } | Step::ShapeOf { .. } | Step::Slice { .. } | Step::Alias { .. } => ensure!(recipe.advanced, "Low-level operation requires advanced: true"),
            Step::Tokenize { max_length, tokenizer, .. } => {
                ensure!((1..=32768).contains(max_length), "Invalid tokenizer length");
                ipxml_schema::validate_relative_path(tokenizer).map_err(anyhow::Error::msg)?;
            }
            Step::Decode { tokenizer, .. } => ipxml_schema::validate_relative_path(tokenizer).map_err(anyhow::Error::msg)?,
            Step::ImageProcessor {config,..}=>ipxml_schema::validate_relative_path(config).map_err(anyhow::Error::msg)?,
            Step::Transform { operations, .. } => {
                ensure!(operations.len() <= 64 && operations.iter().all(safe_transform), "Unsupported or unbounded recipe transform");
            }
            _ => {}
        }
    }
    Ok(())
}

// No embedded scripting in the new recipe interpreter. Native ops only.
fn safe_transform(op: &OpSpec) -> bool {
    !matches!(op, OpSpec::Expr { .. } | OpSpec::ApplyIf { .. } | OpSpec::Resize { .. } | OpSpec::CenterCrop { .. } | OpSpec::MatMul { .. })
}

pub struct RecipeRunner {
    pub recipe: Recipe,
    sessions: BTreeMap<String, Session>,
    tokenizers: HashMap<String, super::tokenizer::NativeTokenizer>,
    plan: super::plan::Plan,
    image_processors: HashMap<String,super::hf_processor::ImageProcessor>,
}

impl RecipeRunner {
    pub fn new(recipe: Recipe, root: &Path, thread_ceiling: usize) -> Result<Self> {
        Self::new_with_ceiling(recipe,root,thread_ceiling,DEFAULT_HOST_BYTES)
    }

    pub fn new_with_ceiling(recipe: Recipe, root: &Path, thread_ceiling: usize, host_state_bytes: usize) -> Result<Self> {
        recipe.validate()?;
        ensure!(recipe.limits.state_bytes<=host_state_bytes && host_state_bytes<=MAX_BYTES,"Recipe state budget exceeds host ceiling");
        let plan=super::plan::compile(&recipe)?;
        ensure!((1..=128).contains(&thread_ceiling), "Invalid thread ceiling");
        let root = root.canonicalize()?;
        if let Some(repo) = &recipe.repository {
            for file in &repo.files {
                let path = local_file(&root,file)?;
                if let Some(hash) = repo.sha256.get(file) { super::artifacts::verify_file(&path,hash)?; }
            }
        }
        let mut sessions = BTreeMap::new();
        for (id, graph) in &recipe.models {
            let mut builder = Session::builder()?;
            let opts = graph.execution.clone().unwrap_or_default();
            let intra = opts.intra_threads.unwrap_or(thread_ceiling);
            let inter = opts.inter_threads.unwrap_or(1);
            ensure!((1..=thread_ceiling).contains(&intra) && (1..=thread_ceiling).contains(&inter), "Graph threads exceed host ceiling");
            macro_rules! configure { ($method:ident, $value:expr) => { builder = builder.$method($value).map_err(|e| anyhow!("Configure {}: {e}", stringify!($method)))?; } }
            configure!(with_intra_threads, intra); configure!(with_inter_threads, inter);
            if let Some(v) = opts.parallel { configure!(with_parallel_execution, v); }
            if let Some(v) = opts.memory_pattern { configure!(with_memory_pattern, v); }
            if let Some(v) = opts.deterministic { configure!(with_deterministic_compute, v); }
            if let Some(v) = opts.intra_spinning { configure!(with_intra_op_spinning, v); }
            if let Some(v) = opts.inter_spinning { configure!(with_inter_op_spinning, v); }
            if let Some(v) = opts.optimization {
                let level = match v { Optimization::Disabled => GraphOptimizationLevel::Disable, Optimization::Basic => GraphOptimizationLevel::Level1, Optimization::Extended => GraphOptimizationLevel::Level2, Optimization::All => GraphOptimizationLevel::Level3 };
                configure!(with_optimization_level, level);
            }
            for (dimension, size) in opts.dimensions { ensure!(size > 0, "Dimension override must be positive"); builder = builder.with_dimension_override(dimension, size).map_err(|e| anyhow!("Dimension override: {e}"))?; }
            if let Some(provider) = opts.provider {
                let device = opts.device_id.unwrap_or(0);
                ensure!((0..32).contains(&device), "Device id must be in 0..32");
                match provider {
                    Provider::Cpu => {
                        builder = builder.with_no_environment_execution_providers().map_err(|e| anyhow!("CPU provider: {e}"))?;
                    }
                    Provider::Cuda => {
                        #[cfg(feature="cuda")]
                        {
                            builder = builder.with_execution_providers([ort::ep::CUDA::default().with_device_id(device).build().error_on_failure()])
                                .map_err(|e| anyhow!("CUDA provider: {e}"))?;
                        }
                        #[cfg(not(feature="cuda"))]
                        bail!("This runtime was not built with CUDA support");
                    }
                    Provider::Tensorrt => {
                        #[cfg(feature="tensorrt")]
                        {
                            builder = builder.with_execution_providers([
                                ort::ep::TensorRT::default().with_device_id(device).build().error_on_failure(),
                                ort::ep::CUDA::default().with_device_id(device).build().error_on_failure(),
                            ]).map_err(|e| anyhow!("TensorRT provider: {e}"))?;
                        }
                        #[cfg(not(feature="tensorrt"))]
                        bail!("This runtime was not built with TensorRT support");
                    }
                }
                if !matches!(provider,Provider::Cpu) && opts.cpu_fallback == Some(false) {
                    builder = builder.with_disable_cpu_fallback().map_err(|e| anyhow!("CPU fallback: {e}"))?;
                }
            } else {
                ensure!(opts.device_id.is_none() && opts.cpu_fallback.is_none(), "Device and fallback settings require an explicit provider");
            }
            let session = builder.commit_from_file(local_file(&root,&graph.path)?)?;
            sessions.insert(id.clone(), session);
        }
        let mut tokenizers = HashMap::new();
        collect_tokenizers(&recipe.pipeline, &root, &mut tokenizers)?;
        let mut image_processors=HashMap::new();
        collect_processors(&recipe.pipeline,&root,&mut image_processors)?;
        verify_invocations(&recipe.pipeline, &sessions)?;
        if recipe.strict_types { super::types::check(&recipe,&sessions)?; }
        if recipe.batchable {
            let Step::Infer {model,..}=&recipe.pipeline[0] else {unreachable!()};
            let graph=&sessions[model];
            for outlet in graph.inputs().iter().chain(graph.outputs().iter()) {
                let ort::value::ValueType::Tensor{shape,..}=outlet.dtype() else {bail!("Batching requires dense tensors")};
                ensure!(!shape.is_empty() && shape[0]==-1,"Batchable graph must expose dynamic batch axis on every input/output");
            }
        }
        Ok(Self { recipe, sessions, tokenizers, plan, image_processors })
    }

    pub fn plan_summary(&self) -> Value { self.plan.summary() }

    pub fn signatures(&self) -> Value {
        json!(self.sessions.iter().map(|(id, s)| json!({
            "id":id,
            "inputs":s.inputs().iter().map(|i| json!({"name":i.name(),"type":format!("{:?}",i.dtype())})).collect::<Vec<_>>(),
            "outputs":s.outputs().iter().map(|o| json!({"name":o.name(),"type":format!("{:?}",o.dtype())})).collect::<Vec<_>>()
        })).collect::<Vec<_>>())
    }

    pub fn predict(&mut self, raw: &Value, seed: u64) -> Result<Value> {
        self.predict_with_events(raw,seed,std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)), &mut |_,_| Ok(()))
    }

    pub fn predict_with_events(&mut self, raw: &Value, seed: u64,
        cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
        event_sink: &mut dyn FnMut(&str,Value)->Result<()>) -> Result<Value> {
        let raw = raw.as_object().context("Expected object keyed by input id")?;
        ensure!(raw.len() == self.recipe.inputs.len(), "Incorrect input count");
        let mut state = HashMap::new();
        for (name, input) in &self.recipe.inputs {
            let v = raw.get(name).with_context(|| format!("Missing input {name}"))?;
            put(&mut state, name, make_tensor(input.dtype, v, input.shape.as_deref())?, self.recipe.limits.state_bytes)?;
        }
        let started = Instant::now();
        let deadline = started + Duration::from_millis(self.recipe.limits.timeout_ms);
        let watchdog = Deadline::new(deadline,cancelled.clone())?;
        let mut execution = ExecutionState { remaining: self.recipe.limits.steps, deadline, run_options: watchdog.options.clone(), cancelled, event_sink, fuse: self.recipe.fuse_elementwise, limit: self.recipe.limits.state_bytes, rng: StdRng::seed_from_u64(seed), timings: Vec::new() };
        if self.recipe.reclaim_unused {
            for (step,live) in self.recipe.pipeline.iter().zip(&self.plan.live_after) {
                execute(std::slice::from_ref(step), &mut self.sessions, &mut self.tokenizers, &self.image_processors, &mut state, &mut execution)?;
                state.retain(|name,_|live.contains(name));
            }
        } else {
            execute(&self.recipe.pipeline, &mut self.sessions, &mut self.tokenizers, &self.image_processors, &mut state, &mut execution)?;
        }
        let mut out = serde_json::Map::new();
        for (name, source) in &self.recipe.outputs { out.insert(name.clone(), export(get(&state,source)?)?); }
        Ok(json!({"outputs":out,"timing":{"total_ms":started.elapsed().as_secs_f64()*1000.0,"stages":execution.timings}}))
    }
}

fn collect_tokenizers(steps: &[Step], root: &Path, out: &mut HashMap<String, super::tokenizer::NativeTokenizer>) -> Result<()> {
    for step in steps {
        match step {
            Step::Tokenize { tokenizer, .. } | Step::Decode { tokenizer, .. } => {
                if !out.contains_key(tokenizer) { out.insert(tokenizer.clone(), super::tokenizer::NativeTokenizer::load(&read_bounded(&local_file(root,tokenizer)?, 32 * 1024 * 1024)?)?); }
            }
            Step::Repeat { steps, .. } => collect_tokenizers(steps,root,out)?,
            Step::If { then, otherwise, .. } => { collect_tokenizers(then,root,out)?; collect_tokenizers(otherwise,root,out)?; }
            _ => {}
        }
    }
    Ok(())
}

fn verify_invocations(steps: &[Step], sessions: &BTreeMap<String, Session>) -> Result<()> {
    for step in steps {
        match step {
            Step::Infer { model, inputs, outputs } => {
                let s = &sessions[model];
                ensure!(inputs.len() == s.inputs().len() && s.inputs().iter().all(|i| inputs.contains_key(i.name())), "Graph {model} input names do not match signature");
                ensure!(outputs.keys().all(|name| s.outputs().iter().any(|o| o.name() == name)), "Graph {model} has unknown output");
            }
            Step::BoundInfer{model,inputs,outputs}=>{
                verify_invocations(&[Step::Infer{model:model.clone(),inputs:inputs.clone(),outputs:outputs.iter().map(|(k,v)|(k.clone(),v.slot.clone())).collect()}],sessions)?;
            }
            Step::Generate { model,token_input,logits,cache,inputs,attention,position,.. } => {
                let mut bindings=inputs.clone();
                bindings.insert(token_input.clone(),String::new());
                let mut outputs=BTreeMap::from([(logits.clone(),"logits".into())]);
                for (name,c) in cache { bindings.insert(name.clone(),String::new()); outputs.insert(c.present.clone(),name.clone()); }
                if let Some(a)=attention { bindings.insert(a.input.clone(),String::new()); }
                if let Some(p)=position { bindings.insert(p.input.clone(),String::new()); }
                verify_invocations(&[Step::Infer{model:model.clone(),inputs:bindings,outputs}],sessions)?;
            }
            Step::Parallel { graphs } => {
                for g in graphs {
                    verify_invocations(&[Step::Infer{model:g.model.clone(),inputs:g.inputs.clone(),outputs:g.outputs.clone()}],sessions)?;
                }
            }
            Step::Repeat { steps, .. } => verify_invocations(steps,sessions)?,
            Step::If { then, otherwise, .. } => { verify_invocations(then,sessions)?; verify_invocations(otherwise,sessions)?; }
            _ => {}
        }
    }
    Ok(())
}

// One watchdog per prediction, not per model step. Cooperative native
// termination is requested at the deadline; a blocked kernel may still need
// the host process supervisor to stop it.
struct Deadline {
    options: std::sync::Arc<ort::session::RunOptions>,
    stop: Option<std::sync::mpsc::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl Deadline {
    fn new(deadline: Instant, cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Result<Self> {
        let options = std::sync::Arc::new(ort::session::RunOptions::new()?);
        let target = options.clone();
        let (tx,rx) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new().name("ipxml-deadline".into()).spawn(move || {
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() || cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                    let _ = target.terminate(); break;
                }
                match rx.recv_timeout(remaining.min(Duration::from_millis(20))) {
                    Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
        })?;
        Ok(Self { options, stop: Some(tx), thread: Some(thread) })
    }
}
impl Drop for Deadline {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() { let _ = stop.send(()); }
        if let Some(thread) = self.thread.take() { let _ = thread.join(); }
    }
}
struct ExecutionState<'a> { remaining: usize, deadline: Instant, run_options: std::sync::Arc<ort::session::RunOptions>, cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>, event_sink: &'a mut dyn FnMut(&str,Value)->Result<()>, fuse: bool, limit: usize, rng: StdRng, timings: Vec<Value> }
impl ExecutionState<'_> {
    fn tick(&mut self) -> Result<()> { ensure!(self.remaining > 0 && Instant::now() <= self.deadline && !self.cancelled.load(std::sync::atomic::Ordering::Relaxed), "Recipe execution budget exceeded or cancelled"); self.remaining -= 1; Ok(()) }
}

fn execute(steps: &[Step], sessions: &mut BTreeMap<String, Session>, tokenizers: &mut HashMap<String, super::tokenizer::NativeTokenizer>, image_processors:&HashMap<String,super::hf_processor::ImageProcessor>, state: &mut HashMap<String, Slot>, e: &mut ExecutionState<'_>) -> Result<()> {
    for step in steps {
        e.tick()?;
        match step {
            Step::Constant { output, value, dtype, shape } => put(state,output,make_tensor(*dtype,value,shape.as_deref())?,e.limit)?,
            Step::Copy { source, output } | Step::Alias { source, output } => {
                // Native immutable values can be aliased without a host copy. Rebinding
                // a variable never mutates the storage referenced by another slot.
                let slot = match get(state,source)? { Slot::Text(s) => Slot::Text(s.clone()), Slot::Tensor(t) => Slot::Tensor(t.clone()), Slot::DeviceTensor(t)=>Slot::DeviceTensor(t.clone()), Slot::Bytes(b) => Slot::Bytes(b.clone()), Slot::Messages(m)=>Slot::Messages(m.clone()), Slot::Json(v)=>Slot::Json(v.clone()) };
                put(state,output,slot,e.limit)?;
            }
            Step::Emit { source, name } => {
                ensure!(!name.is_empty() && name.len()<=64 && name.bytes().all(|b| b.is_ascii_alphanumeric() || b==b'_' || b==b'-'), "Invalid event name");
                let slot = get(state,source)?;
                ensure!(slot.bytes()? <= 64*1024,"Emitted value exceeds limit");
                (e.event_sink)(name,export(slot)?)?;
            }
            Step::Drop { source } => { ensure!(state.remove(source).is_some(), "Unknown drop source"); }
            Step::Infer { model, inputs, outputs } => {
                let session = sessions.get_mut(model).context("Missing graph")?;
                let now = Instant::now();
                // Borrow native values directly, including int64 tokens and recurrent state.
                let values = inputs.iter().map(|(name,slot)| Ok((name.as_str(), get(state,slot)?.tensor()?))).collect::<Result<Vec<_>>>()?;
                let mut result = session.run_with_options(values,&*e.run_options)?;
                let mut selected = Vec::new();
                for (name, dest) in outputs {
                    let value = result.remove(name).with_context(|| format!("Missing graph output {name}"))?;
                    selected.push((dest, Slot::native(value)));
                }
                drop(result);
                for (dest, value) in selected { put(state,dest,value,e.limit)?; }
                e.timings.push(json!({"model":model,"ms":now.elapsed().as_secs_f64()*1000.0}));
            }
            Step::BoundInfer{model,inputs,outputs}=>{
                use ort::memory::{AllocationDevice,AllocatorType,MemoryInfo,MemoryType};
                let session=sessions.get_mut(model).context("Missing bound graph")?;
                let mut binding=session.create_binding()?;
                for (name,src) in inputs {binding.bind_input(name.as_str(),get(state,src)?.tensor()?)?;}
                // Explicit output placement; ORT owns allocation and transfers.
                // A fresh binding is used on every invocation to prevent mutable
                // output storage from being shared with an earlier recipe slot.
                for (name,out) in outputs{
                    let device=match out.device{OutputDevice::Cpu=>AllocationDevice::CPU,OutputDevice::Cuda=>AllocationDevice::CUDA};
                    let memory=MemoryInfo::new(device,out.device_id.unwrap_or(0),AllocatorType::Device,MemoryType::Default)?;
                    binding.bind_output_to_device(name.as_str(),&memory)?;
                }
                let started=Instant::now();
                let mut result=session.run_binding_with_options(&binding,&*e.run_options)?;
                let mut selected=Vec::new();
                for (name,out) in outputs{
                    let value=result.remove(name.as_str()).context("Missing bound graph output")?;
                    let slot=match out.device{OutputDevice::Cpu=>Slot::native(value),OutputDevice::Cuda=>Slot::DeviceTensor(std::sync::Arc::new(value))};
                    selected.push((&out.slot,slot));
                }
                drop(result);drop(binding);
                for (name,slot) in selected {put(state,name,slot,e.limit)?;}
                e.timings.push(json!({"model":model,"ms":started.elapsed().as_secs_f64()*1000.0,"io_binding":true}));
            }
            Step::Generate { model,token_input,initial_token,logits,cache,inputs,attention,position,max_new_tokens,eos,output,temperature,top_k,top_p,emit,include_initial } => {
                let mut token=vec![int_scalar(get(state,initial_token)?)?];
                let mut cache_values=cache.iter().map(|(name,c)|{
                    match get(state,&c.initial)? { Slot::Tensor(v)|Slot::DeviceTensor(v)=>Ok((name.clone(),v.clone())),_=>bail!("Cache must be a tensor") }
                }).collect::<Result<BTreeMap<_,_>>>()?;
                let mut mask=attention.as_ref().map(|a|->Result<Vec<i64>>{
                    let (shape,data)=get(state,&a.initial)?.cpu_tensor()?.try_extract_tensor::<i64>()?;
                    ensure!(shape.len()==2 && shape[0]==1 && data.len()<=32768 && data.iter().all(|v|*v==0||*v==1),"Expected [1,sequence] int64 attention mask");
                    Ok(data.to_vec())
                }).transpose()?;
                let mut pos=position.as_ref().map(|p|int_scalar(get(state,&p.start)?)).transpose()?;
                ensure!(temperature.is_finite() && *temperature>=0.0,"Invalid temperature");
                if let Some(p)=top_p {ensure!(p.is_finite()&&*p>0.0&&*p<=1.0,"Invalid top_p");}
                if let Some(k)=top_k {ensure!(*k>0,"Invalid top_k");}
                let mut generated=Vec::new();
                if *include_initial {
                    generated.push(token[0]);
                    if let Some(name)=emit { (e.event_sink)(name,json!({"token_id":token[0],"index":0}))?; }
                }
                let session=sessions.get_mut(model).context("Missing decoder")?;
                while generated.len()<*max_new_tokens && !generated.last().is_some_and(|id|eos.contains(id)) {
                    e.tick()?;
                    let token_value=Tensor::from_array((vec![1,1],token.clone()))?.into_dyn();
                    let mask_value=mask.as_ref().map(|m|Tensor::from_array((vec![1,m.len()],m.clone())).map(|t|t.into_dyn())).transpose()?;
                    let pos_value=pos.map(|p|Tensor::from_array((vec![1,1],vec![p])).map(|t|t.into_dyn())).transpose()?;
                    let mut args=vec![(token_input.as_str(),&token_value)];
                    for (name,src) in inputs { args.push((name.as_str(),get(state,src)?.tensor()?)); }
                    for (name,value) in &cache_values { args.push((name.as_str(),value.as_ref())); }
                    if let (Some(a),Some(v))=(attention,&mask_value) {args.push((a.input.as_str(),v));}
                    if let (Some(p),Some(v))=(position,&pos_value) {args.push((p.input.as_str(),v));}
                    let started=Instant::now();
                    let mut result=session.run_with_options(args,&*e.run_options)?;
                    let value=result.remove(logits.as_str()).context("Missing decoder logits")?;
                    // Sampling from the last sequence position; do not copy the whole logits tensor.
                    let last=last_logits(&value)?;
                    let id=sample(&last,*temperature,*top_k,*top_p,&mut e.rng)? as i64;
                    let mut next_cache=BTreeMap::new();
                    let mut bytes=0usize;
                    for (name,c) in cache {
                        let slot=Slot::native(result.remove(c.present.as_str()).context("Missing present cache")?);
                        bytes=bytes.checked_add(slot.bytes()?).context("Cache byte overflow")?;
                        if let Slot::Tensor(v)=slot { next_cache.insert(name.clone(),v); }
                    }
                    // Count all still-live slots plus new cache, conservatively; host
                    // memory controls are still required for temporary native allocations.
                    for slot in state.values() { bytes=bytes.checked_add(slot.bytes()?).context("State byte overflow")?; }
                    ensure!(bytes<=e.limit,"Generation cache exceeds state budget");
                    drop(result);
                    cache_values=next_cache;
                    generated.push(id);
                    e.timings.push(json!({"model":model,"ms":started.elapsed().as_secs_f64()*1000.0,"decode_step":generated.len()}));
                    if let Some(name)=emit { (e.event_sink)(name,json!({"token_id":id,"index":generated.len()-1}))?; }
                    if eos.contains(&id) {break;}
                    token[0]=id;
                    if let Some(m)=&mut mask { ensure!(m.len()<32768,"Attention length limit"); m.push(1); }
                    if let Some(p)=&mut pos {*p=p.checked_add(1).context("Position overflow")?;}
                }
                let len=generated.len();
                put(state,output,Slot::native(Tensor::from_array((vec![1,len],generated))?.into_dyn()),e.limit)?;
            }
            Step::Parallel { graphs } => {
                // Each graph has an independent session and immutable inputs.
                // Remove the sessions from the map for the duration of the scoped
                // workers, then restore even when an inference returns an error.
                let mut jobs=Vec::new();
                for graph in graphs {
                    let session=sessions.remove(&graph.model).context("Missing parallel graph")?;
                    jobs.push((graph,session));
                }
                let options=&*e.run_options;
                let shared=&*state;
                let outcomes=std::thread::scope(|scope| {
                    let handles=jobs.into_iter().map(|(g,mut session)|scope.spawn(move || {
                        let started=Instant::now();
                        let result=(|| -> Result<Vec<(String,Slot)>> {
                            let values=g.inputs.iter().map(|(name,src)|Ok((name.as_str(),get(shared,src)?.tensor()?))).collect::<Result<Vec<_>>>()?;
                            let mut result=session.run_with_options(values,options)?;
                            let mut selected=Vec::new();
                            for (name,dest) in &g.outputs {
                                selected.push((dest.clone(),Slot::native(result.remove(name).context("Missing parallel output")?)));
                            }
                            Ok(selected)
                        })();
                        (g.model.clone(),session,result,started.elapsed().as_secs_f64()*1000.0)
                    })).collect::<Vec<_>>();
                    handles.into_iter().map(|h|h.join()).collect::<Vec<_>>()
                });
                let mut pending=Vec::new();
                let mut failure=None;
                for outcome in outcomes {
                    match outcome {
                        Ok((id,session,result,ms))=>{
                            sessions.insert(id.clone(),session);
                            e.timings.push(json!({"model":id,"ms":ms,"parallel":true}));
                            match result { Ok(values)=>pending.extend(values),Err(err)=>failure=Some(err) }
                        }
                        Err(panic)=>std::panic::resume_unwind(panic),
                    }
                }
                if let Some(err)=failure { return Err(err); }
                for (name,value) in pending { put(state,&name,value,e.limit)?; }
            }
            Step::Transform { source, output, operations } => {
                let mut tensor = CoreTensor::new(float_array(get(state,source)?)?);
                let mut i=0;
                while i<operations.len(){
                    if e.fuse && scalar_op(&operations[i]).is_some(){
                        let mut ops=Vec::new();
                        while i<operations.len(){
                            let Some(op)=scalar_op(&operations[i]) else{break};
                            ops.push(op);i+=1;
                        }
                        tensor.data.mapv_inplace(|mut v|{for op in &ops{v=op.apply(v);}v});
                    }else{
                        tensor=apply_ops(tensor,std::slice::from_ref(&operations[i]))?;
                        check_shape(tensor.shape())?;i+=1;
                    }
                }
                put(state,output,from_float(tensor.into_data())?,e.limit)?;
            }
            Step::Cast { source, output, dtype } => {
                let mut v = export(get(state,source)?)?;
                ensure!(v.is_object() && !matches!(dtype,DType::String|DType::Bytes|DType::Messages), "Cast supports numeric tensors");
                v["dtype"] = serde_json::to_value(dtype)?;
                if matches!(dtype,DType::Int64|DType::Int32|DType::Int8|DType::Uint8) {
                    for item in v["data"].as_array_mut().context("Missing data")? {
                        if !item.is_i64() && !item.is_u64() {
                            let n = item.as_f64().context("Expected numeric value")?;
                            ensure!(n.is_finite() && n.fract() == 0.0 && n >= i64::MIN as f64 && n < -(i64::MIN as f64), "Cast would lose integer precision");
                            *item = json!(n as i64);
                        }
                    }
                }
                put(state,output,make_tensor(*dtype,&v,None)?,e.limit)?;
            }
            Step::Reshape {source,output,shape}=>{
                let slot=reshape_slot(get(state,source)?,shape)?;
                put(state,output,slot,e.limit)?;
            }
            Step::ReshapeFrom {source,shape,output}=>{
                let shape=shape_value(get(state,shape)?)?;
                let slot=reshape_slot(get(state,source)?,&shape)?;
                put(state,output,slot,e.limit)?;
            }
            Step::Concat { sources, output, axis } => {
                ensure!(!sources.is_empty() && sources.len() <= 32, "Invalid concat sources");
                // Exact int64 concatenation along axis 1 supports token accumulation.
                let first = get(state,&sources[0])?.cpu_tensor()?;
                let slot = if first.try_extract_tensor::<i64>().is_ok() {
                    let arrays = sources.iter().map(|s| {
                        let (shape,data) = get(state,s)?.cpu_tensor()?.try_extract_tensor::<i64>()?;
                        ensure!(dims(shape)?<=crate::MAX_TENSOR_ELEMENTS,"CPU concat limit");
                        Ok(ArrayD::from_shape_vec(IxDyn(&shape.iter().map(|&x| x as usize).collect::<Vec<_>>()),data.to_vec())?)
                    }).collect::<Result<Vec<_>>>()?;
                    ensure!(*axis < arrays[0].ndim(), "Concat axis out of bounds");
                    let total = arrays.iter().try_fold(0usize, |a,v| a.checked_add(v.len()).context("Concat size overflow"))?;
                    ensure!(total <= crate::MAX_TENSOR_ELEMENTS, "Concat size limit");
                    let views = arrays.iter().map(|a| a.view()).collect::<Vec<_>>();
                    Slot::native(Tensor::from_array(ndarray::concatenate(Axis(*axis),&views)?)?.into_dyn())
                } else {
                    let arrays = sources.iter().map(|s| float_array(get(state,s)?)).collect::<Result<Vec<_>>>()?;
                    ensure!(*axis < arrays[0].ndim(), "Concat axis out of bounds");
                    let total = arrays.iter().try_fold(0usize, |a,v| a.checked_add(v.len()).context("Concat size overflow"))?;
                    ensure!(total <= crate::MAX_TENSOR_ELEMENTS, "Concat size limit");
                    from_float(ndarray::concatenate(Axis(*axis),&arrays.iter().map(|a| a.view()).collect::<Vec<_>>())?)?
                };
                put(state,output,slot,e.limit)?;
            }
            Step::Fill {output,dtype,shape,value}=>{
                let slot=fill_slot(*dtype,shape,value)?;
                put(state,output,slot,e.limit)?;
            }
            Step::FillFrom {output,dtype,shape,value}=>{
                let shape=shape_value(get(state,shape)?)?;
                let slot=fill_slot(*dtype,&shape,value)?;
                put(state,output,slot,e.limit)?;
            }
            Step::ShapeOf { source, output } => {
                let ort::value::ValueType::Tensor { shape, .. } = get(state,source)?.tensor()?.dtype() else { bail!("Expected tensor") };
                let dims = shape.to_vec();
                put(state,output,Slot::native(Tensor::from_array((vec![dims.len()],dims))?.into_dyn()),e.limit)?;
            }
            Step::Slice { source, output, axis, start, end } => {
                let t = get(state,source)?.cpu_tensor()?;
                macro_rules! slice { ($ty:ty) => {{
                    let (shape,data) = t.try_extract_tensor::<$ty>()?;
                    ensure!(dims(shape)?<=crate::MAX_TENSOR_ELEMENTS,"CPU slice limit");
                    let shape = shape.iter().map(|&x| x as usize).collect::<Vec<_>>();
                    ensure!(*axis < shape.len() && start <= end && *end <= shape[*axis],"Invalid slice");
                    let arr = ArrayD::from_shape_vec(IxDyn(&shape),data.to_vec())?;
                    Slot::native(Tensor::from_array(arr.slice_axis(Axis(*axis),ndarray::Slice::from(*start..*end)).to_owned())?.into_dyn())
                }}; }
                let slot = if t.try_extract_tensor::<i64>().is_ok() { slice!(i64) }
                    else if t.try_extract_tensor::<f32>().is_ok() { slice!(f32) }
                    else if t.try_extract_tensor::<half::f16>().is_ok() { slice!(half::f16) }
                    else if t.try_extract_tensor::<half::bf16>().is_ok() { slice!(half::bf16) }
                    else { bail!("Slice dtype unsupported"); };
                put(state,output,slot,e.limit)?;
            }
            Step::IntBinary{left,right,output,operator}=>{
                let a=int_array(get(state,left)?)?;let b=int_array(get(state,right)?)?;
                let shape=broadcast_shape(a.shape(),b.shape())?;
                let a=a.broadcast(IxDyn(&shape)).context("Broadcast left")?;
                let b=b.broadcast(IxDyn(&shape)).context("Broadcast right")?;
                let data=a.iter().zip(b.iter()).map(|(&x,&y)|match operator{
                    Binary::Add=>x.checked_add(y),Binary::Sub=>x.checked_sub(y),Binary::Mul=>x.checked_mul(y),Binary::Div=>x.checked_div(y),Binary::Min=>Some(x.min(y)),Binary::Max=>Some(x.max(y))
                }.context("Integer arithmetic overflow or division by zero")).collect::<Result<Vec<_>>>()?;
                put(state,output,Slot::native(Tensor::from_array((shape,data))?.into_dyn()),e.limit)?;
            }
            Step::Compare{left,right,output,operator}=>{
                let a=int_array(get(state,left)?)?;let b=int_array(get(state,right)?)?;
                let shape=broadcast_shape(a.shape(),b.shape())?;
                let a=a.broadcast(IxDyn(&shape)).context("Broadcast left")?;let b=b.broadcast(IxDyn(&shape)).context("Broadcast right")?;
                let data=a.iter().zip(b.iter()).map(|(&x,&y)|i64::from(match operator{
                    Comparison::Eq=>x==y,Comparison::Ne=>x!=y,Comparison::Lt=>x<y,Comparison::Le=>x<=y,Comparison::Gt=>x>y,Comparison::Ge=>x>=y,
                })).collect::<Vec<_>>();
                put(state,output,Slot::native(Tensor::from_array((shape,data))?.into_dyn()),e.limit)?;
            }
            Step::Range{start,stop,step,output}=>{
                let a=int_scalar(get(state,start)?)? as i128;let b=int_scalar(get(state,stop)?)? as i128;let d=*step as i128;
                ensure!(d!=0,"Range step cannot be zero");
                let n=if (d>0&&b>a)||(d<0&&b<a){((b-a).abs()+d.abs()-1)/d.abs()}else{0};
                ensure!(n<=crate::MAX_TENSOR_ELEMENTS as i128,"Range length limit");
                let data=(0..n).map(|i|i64::try_from(a+i*d).context("Range overflow")).collect::<Result<Vec<_>>>()?;
                put(state,output,Slot::native(Tensor::from_array((vec![data.len()],data))?.into_dyn()),e.limit)?;
            }
            Step::Gather{source,indices,axis,output}=>{
                let (_,idx)=get(state,indices)?.cpu_tensor()?.try_extract_tensor::<i64>()?;
                ensure!(idx.len()<=crate::MAX_TENSOR_ELEMENTS,"Gather index limit");
                let slot=gather_slot(get(state,source)?,idx,*axis)?;
                put(state,output,slot,e.limit)?;
            }
            Step::Matmul{left,right,output}=>{
                let a=float_array(get(state,left)?)?.into_dimensionality::<ndarray::Ix2>()?;
                let b=float_array(get(state,right)?)?.into_dimensionality::<ndarray::Ix2>()?;
                ensure!(a.ncols()==b.nrows(),"Matmul inner dimension mismatch");
                check_shape(&[a.nrows(),b.ncols()])?;
                ensure!(a.nrows().checked_mul(a.ncols()).and_then(|v|v.checked_mul(b.ncols())).is_some_and(|n|n<=256*1024*1024),"CPU matmul work limit");
                put(state,output,from_float(a.dot(&b).into_dyn())?,e.limit)?;
            }
            Step::DdimFrom{sample,prediction,output,alpha,previous_alpha,prediction_type}=>{
                let x=float_array(get(state,sample)?)?;let p=float_array(get(state,prediction)?)?;
                let a=float_scalar(get(state,alpha)?)?;let prev=float_scalar(get(state,previous_alpha)?)?;
                put(state,output,from_float(super::processors::ddim(x,p,a,prev,*prediction_type)?)?,e.limit)?;
            }
            Step::Binary { left, right, output, operator } => {
                let a = float_array(get(state,left)?)?;
                let b = float_array(get(state,right)?)?;
                let rank = a.ndim().max(b.ndim());
                let mut shape = vec![1;rank];
                for i in 0..rank {
                    let ai = a.ndim().checked_sub(i+1).map(|j| a.shape()[j]).unwrap_or(1);
                    let bi = b.ndim().checked_sub(i+1).map(|j| b.shape()[j]).unwrap_or(1);
                    ensure!(ai == bi || ai==1 || bi==1,"Incompatible broadcast shape");
                    shape[rank-i-1] = if ai==1 { bi } else { ai };
                }
                check_shape(&shape)?;
                let a = a.broadcast(IxDyn(&shape)).context("Broadcast left")?;
                let b = b.broadcast(IxDyn(&shape)).context("Broadcast right")?;
                let mut out = ArrayD::<f32>::zeros(IxDyn(&shape));
                ndarray::Zip::from(&mut out).and(a).and(b).for_each(|o,&x,&y| *o = match operator {
                    Binary::Add => x+y, Binary::Sub => x-y, Binary::Mul => x*y, Binary::Div => x/y, Binary::Min => x.min(y), Binary::Max => x.max(y),
                });
                put(state,output,from_float(out)?,e.limit)?;
            }
            Step::MaskedMean { source, mask, output } => {
                let x = float_array(get(state,source)?)?;
                ensure!(x.ndim() == 3, "Masked mean expects [batch, tokens, hidden]");
                let (shape, m) = get(state,mask)?.cpu_tensor()?.try_extract_tensor::<i64>()?;
                let (b,t,h) = (x.shape()[0],x.shape()[1],x.shape()[2]);
                ensure!(shape.to_vec() == vec![b as i64,t as i64] && m.iter().all(|&v| v==0 || v==1), "Invalid attention mask");
                let mut pooled = ArrayD::<f32>::zeros(IxDyn(&[b,h]));
                for bi in 0..b {
                    let mut count = 0;
                    for ti in 0..t { if m[bi*t+ti] == 1 { count += 1; for hi in 0..h { pooled[[bi,hi]] += x[[bi,ti,hi]]; } } }
                    ensure!(count > 0, "Empty attention mask");
                    for hi in 0..h { pooled[[bi,hi]] /= count as f32; }
                }
                put(state,output,from_float(pooled)?,e.limit)?;
            }
            Step::ImageDecode { source, output, width, height, layout, color, filter } => {
                let array = super::media::decode_image(get(state,source)?.binary()?,*width,*height,*layout,*color,*filter)?;
                put(state,output,from_float(array)?,e.limit)?;
            }
            Step::AudioDecode { source, output, sample_rate } => {
                let array = super::media::decode_audio(get(state,source)?.binary()?,*sample_rate)?;
                put(state,output,from_float(array)?,e.limit)?;
            }
            Step::ImageProcessor {source,output,config}=>{
                let processor=image_processors.get(config).context("Image processor not loaded")?;
                put(state,output,from_float(processor.process(get(state,source)?.binary()?)?)?,e.limit)?;
            }
            Step::PadOrTrim {source,output,axis,length,value}=>{
                let data=float_array(get(state,source)?)?;
                ensure!(*axis<data.ndim()&&*length>0&&value.is_finite(),"Invalid pad/trim");
                let mut shape=data.shape().to_vec();shape[*axis]=*length;
                check_shape(&shape)?;
                let n=(*length).min(data.shape()[*axis]);
                let mut out=ArrayD::from_elem(IxDyn(&shape),*value);
                out.slice_axis_mut(Axis(*axis),ndarray::Slice::from(..n)).assign(&data.slice_axis(Axis(*axis),ndarray::Slice::from(..n)));
                put(state,output,from_float(out)?,e.limit)?;
            }
            Step::Stft {source,output,fft_size,hop,center}=>{
                let arr=float_array(get(state,source)?)?;
                put(state,output,from_float(super::processors::stft(&arr,*fft_size,*hop,*center)?)?,e.limit)?;
            }
            Step::Mel {source,output,sample_rate,fft_size,bands,min_hz,max_hz,slaney}=>{
                let arr=float_array(get(state,source)?)?;
                put(state,output,from_float(super::processors::mel(&arr,*sample_rate,*fft_size,*bands,*min_hz,*max_hz,*slaney)?)?,e.limit)?;
            }
            Step::LogMel {source,output,floor,dynamic_range,whisper_scale}=>{
                let arr=float_array(get(state,source)?)?;
                put(state,output,from_float(super::processors::log_mel(arr,*floor,*dynamic_range,*whisper_scale)?)?,e.limit)?;
            }
            Step::Noise {output,shape}=>{
                let n=check_shape(shape)?;
                let mut data=Vec::with_capacity(n);
                while data.len()<n {
                    let u=e.rng.gen_range(f64::MIN_POSITIVE..1.0f64);
                    let v=e.rng.gen_range(0.0..std::f64::consts::TAU);
                    let r=(-2.0*u.ln()).sqrt();
                    data.push((r*v.cos()) as f32);
                    if data.len()<n {data.push((r*v.sin()) as f32);}
                }
                put(state,output,from_float(ArrayD::from_shape_vec(IxDyn(shape),data)?)?,e.limit)?;
            }
            Step::Guidance {unconditioned,conditioned,output,scale}=>{
                let a=float_array(get(state,unconditioned)?)?;
                let b=float_array(get(state,conditioned)?)?;
                ensure!(a.shape()==b.shape() && scale.is_finite(),"Invalid classifier-free guidance");
                let arr=&a+&((&b-&a)* *scale);
                put(state,output,from_float(arr)?,e.limit)?;
            }
            Step::Ddim {sample,prediction,output,alpha,previous_alpha,prediction_type}=>{
                let x=float_array(get(state,sample)?)?;
                let p=float_array(get(state,prediction)?)?;
                let arr=super::processors::ddim(x,p,*alpha,*previous_alpha,*prediction_type)?;
                put(state,output,from_float(arr)?,e.limit)?;
            }
            Step::FormatChat {source,output,format,generation_prompt}=>{
                let Slot::Messages(messages)=get(state,source)? else {bail!("Expected messages input")};
                let text=super::processors::format_chat(messages,*format,*generation_prompt)?;
                put(state,output,Slot::Text(text),e.limit)?;
            }
            Step::SequenceMeta{mask,attention,position}=>{
                let (shape,data)=get(state,mask)?.cpu_tensor()?.try_extract_tensor::<i64>()?;
                ensure!(shape.len()==2&&shape[0]==1&&data.len()<32768&&!data.is_empty()&&data.iter().all(|&v|v==1),"Sequence metadata requires one unpadded prompt");
                let pos=data.len() as i64;
                let mut extended=data.to_vec();extended.push(1);
                let mask=Slot::native(Tensor::from_array((vec![1,extended.len()],extended))?.into_dyn());
                let position_value=Slot::native(Tensor::from_array((vec![1,1],vec![pos]))?.into_dyn());
                put(state,attention,mask,e.limit)?;
                put(state,position,position_value,e.limit)?;
            }
            Step::Classify{source,output,top_k,softmax,labels}=>{
                let scores=last_logits(get(state,source)?.cpu_tensor()?)?;
                ensure!(*top_k>0&&*top_k<=scores.len()&&*top_k<=1024,"Invalid classification top_k");
                if let Some(labels)=labels{ensure!(labels.len()==scores.len(),"Class label count mismatch");}
                let weights=if *softmax{
                    let max=scores.iter().copied().fold(f32::NEG_INFINITY,f32::max);
                    let mut w=scores.iter().map(|v|(*v as f64-max as f64).exp()).collect::<Vec<_>>();
                    let sum=w.iter().sum::<f64>();for x in &mut w{*x/=sum;}w
                }else{scores.iter().map(|v|*v as f64).collect()};
                let mut ranked=(0..scores.len()).collect::<Vec<_>>();
                ranked.sort_unstable_by(|&a,&b|weights[b].total_cmp(&weights[a]).then(a.cmp(&b)));
                ranked.truncate(*top_k);
                let result=ranked.into_iter().map(|i|json!({"id":i,"label":labels.as_ref().map(|v|&v[i]),"score":weights[i]})).collect::<Vec<_>>();
                put(state,output,Slot::Json(std::sync::Arc::new(json!(result))),e.limit)?;
            }
            Step::ImageEncode{source,output,layout,color,min,max}=>{
                let x=float_array(get(state,source)?)?;
                let result=super::media::encode_image(&x,*layout,*color,*min,*max)?;
                put(state,output,Slot::Json(std::sync::Arc::new(result)),e.limit)?;
            }
            Step::AudioEncode{source,output,sample_rate}=>{
                let x=float_array(get(state,source)?)?;
                let result=super::media::encode_audio(&x,*sample_rate)?;
                put(state,output,Slot::Json(std::sync::Arc::new(result)),e.limit)?;
            }
            Step::Nms { boxes, scores, output, iou_threshold, score_threshold, max_output } => {
                let boxes = float_array(get(state,boxes)?)?;
                let scores = float_array(get(state,scores)?)?;
                let indices = super::media::nms(&boxes,&scores,*iou_threshold,*score_threshold,*max_output)?;
                let n = indices.len();
                put(state,output,Slot::native(Tensor::from_array((vec![n],indices))?.into_dyn()),e.limit)?;
            }
            Step::Tokenize { source, pair, tokenizer, output, mask, token_type_ids, max_length, pad_to_max, pad_token, special_tokens } => {
                let text = get(state,source)?.text()?;
                let second = pair.as_ref().map(|s| get(state,s)?.text()).transpose()?;
                let encoded = tokenizers.get_mut(tokenizer).context("Tokenizer not loaded")?.encode(text,second,*max_length,*pad_to_max,pad_token.as_deref(),*special_tokens)?;
                let n = encoded.ids.len();
                let ids = Slot::native(Tensor::from_array((vec![1,n],encoded.ids))?.into_dyn());
                let attention = Slot::native(Tensor::from_array((vec![1,n],encoded.mask))?.into_dyn());
                put(state,output,ids,e.limit)?; put(state,mask,attention,e.limit)?;
                if let Some(dest) = token_type_ids { put(state,dest,Slot::native(Tensor::from_array((vec![1,n],encoded.types))?.into_dyn()),e.limit)?; }
            }
            Step::Decode { source, tokenizer, output } => {
                let (_,ids) = get(state,source)?.cpu_tensor()?.try_extract_tensor::<i64>()?;
                let text = tokenizers[tokenizer].decode(ids)?;
                put(state,output,Slot::Text(text),e.limit)?;
            }
            Step::Sample { source, output, temperature, top_k, top_p } => {
                let last=last_logits(get(state,source)?.cpu_tensor()?)?;
                let token=sample(&last,*temperature,*top_k,*top_p,&mut e.rng)?;
                put(state,output,Slot::native(Tensor::from_array((vec![1,1],vec![token as i64]))?.into_dyn()),e.limit)?;
            }
            Step::Repeat { count, until, index, steps } => {
                for i in 0..*count {
                    e.tick()?;
                    if let Some(name)=index {put(state,name,Slot::native(Tensor::from_array((Vec::<usize>::new(),vec![i as i64]))?.into_dyn()),e.limit)?;}
                    execute(steps,sessions,tokenizers,image_processors,state,e)?;
                    if let Some(c)=until {if condition(state,c)?{break;}}
                }
            }
            Step::If { condition: c, then, otherwise } => { let chosen = if condition(state,c)? { then } else { otherwise }; execute(chosen,sessions,tokenizers,image_processors,state,e)?; }
        }
        ensure!(Instant::now() <= e.deadline && !e.cancelled.load(std::sync::atomic::Ordering::Relaxed), "Recipe execution deadline exceeded or cancelled");
    }
    Ok(())
}

fn sample(logits: &[f32], temperature: f32, top_k: Option<usize>, top_p: Option<f32>, rng: &mut StdRng) -> Result<usize> {
    ensure!(temperature.is_finite() && temperature >= 0.0, "Invalid temperature");
    if let Some(p) = top_p { ensure!(p.is_finite() && p > 0.0 && p <= 1.0, "Invalid top_p"); }
    if let Some(k) = top_k { ensure!(k > 0 && k <= logits.len(), "Invalid top_k"); }
    ensure!(!logits.is_empty()&&logits.iter().all(|v|v.is_finite()),"Invalid logits");
    if temperature==0.0 {
        let mut best=0;
        for i in 1..logits.len(){if logits[i]>logits[best]{best=i;}}
        return Ok(best);
    }
    let mut ranked=logits.iter().copied().enumerate().collect::<Vec<_>>();
    let cmp=|a:&(usize,f32),b:&(usize,f32)|b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if let Some(k)=top_k {
        if k<ranked.len(){ranked.select_nth_unstable_by(k,cmp);ranked.truncate(k);}
    }
    ranked.sort_unstable_by(cmp);
    let max = ranked[0].1 as f64;
    let mut weights = ranked.iter().map(|(_,v)| ((*v as f64-max)/temperature as f64).exp()).collect::<Vec<_>>();
    if let Some(p) = top_p {
        let total = weights.iter().sum::<f64>(); let mut acc = 0.0; let mut n = 0;
        for w in &weights { acc += w; n += 1; if acc/total >= p as f64 { break; } }
        weights.truncate(n);
    }
    let total = weights.iter().sum::<f64>(); let mut pick = rng.gen_range(0.0..total);
    for (i,w) in weights.iter().enumerate() { if pick < *w { return Ok(ranked[i].0); } pick -= w; }
    Ok(ranked[weights.len()-1].0)
}

fn verify_tokenizer_files(steps: &[Step], files: &HashSet<&String>) -> Result<()> {
    for step in steps {
        match step {
            Step::Tokenize { tokenizer, .. } | Step::Decode { tokenizer, .. } => ensure!(files.contains(tokenizer), "Tokenizer must be listed in repository.files"),
            Step::ImageProcessor{config,..}=>ensure!(files.contains(config),"Image processor must be listed in repository.files"),
            Step::Repeat { steps, .. } => verify_tokenizer_files(steps,files)?,
            Step::If { then, otherwise, .. } => { verify_tokenizer_files(then,files)?; verify_tokenizer_files(otherwise,files)?; }
            _ => {}
        }
    }
    Ok(())
}

#[derive(Clone,Copy)]
enum ScalarOp { Add(f32),Sub(f32),Mul(f32),Div(f32),Relu,Abs }
impl ScalarOp {
    fn apply(self,x:f32)->f32 {
        match self{Self::Add(v)=>x+v,Self::Sub(v)=>x-v,Self::Mul(v)=>x*v,Self::Div(v)=>x/v,Self::Relu=>x.max(0.),Self::Abs=>x.abs()}
    }
}
fn scalar_op(op:&OpSpec)->Option<ScalarOp>{
    match op{
        OpSpec::Scale{factor}=>Some(ScalarOp::Mul(*factor)),
        OpSpec::Add{value:Some(v),tensor:None}=>Some(ScalarOp::Add(*v)),
        OpSpec::Sub{value:Some(v),tensor:None}=>Some(ScalarOp::Sub(*v)),
        OpSpec::Mul{value:Some(v),tensor:None}=>Some(ScalarOp::Mul(*v)),
        OpSpec::Div{value:Some(v),tensor:None}=>Some(ScalarOp::Div(*v)),
        OpSpec::Relu=>Some(ScalarOp::Relu),
        OpSpec::Abs=>Some(ScalarOp::Abs),
        _=>None,
    }
}

fn collect_processors(steps:&[Step],root:&Path,out:&mut HashMap<String,super::hf_processor::ImageProcessor>)->Result<()>{
    for step in steps {
        match step {
            Step::ImageProcessor{config,..}=>{
                if !out.contains_key(config){out.insert(config.clone(),super::hf_processor::ImageProcessor::load(&read_bounded(&local_file(root,config)?,1024*1024)?)?);}
            }
            Step::Repeat{steps,..}=>collect_processors(steps,root,out)?,
            Step::If{then,otherwise,..}=>{collect_processors(then,root,out)?;collect_processors(otherwise,root,out)?;}
            _=>{}
        }
    }
    Ok(())
}

// Extract only the final vocabulary lane, preserving half-precision graph
// compatibility without copying an entire prompt-length logits tensor.
fn last_logits(value:&DynValue)->Result<Vec<f32>>{
    macro_rules! extract{($ty:ty,$convert:expr)=>{
        if let Ok((shape,data))=value.try_extract_tensor::<$ty>(){
            ensure!((1..=3).contains(&shape.len())&&(shape.len()==1||shape[0]==1),"Expected one logits sequence");
            let vocab=usize::try_from(*shape.last().context("Missing vocabulary axis")?)?;
            ensure!(vocab>0&&vocab<=1_000_000&&data.len()>=vocab,"Invalid vocabulary size");
            let last=data[data.len()-vocab..].iter().map($convert).collect::<Vec<_>>();
            ensure!(last.iter().all(|v|v.is_finite()),"Non-finite logits");return Ok(last);
        }
    }}
    extract!(f32,|v:&f32|*v);
    extract!(half::f16,|v:&half::f16|v.to_f32());
    extract!(half::bf16,|v:&half::bf16|v.to_f32());
    bail!("Logits must be float32, float16 or bfloat16")
}

fn fill_slot(dtype:DType,shape:&[usize],value:&Value)->Result<Slot>{
    let n = check_shape(shape)?;
    // Avoid building a giant JSON array: construct the native typed value directly.
    macro_rules! fill { ($ty:ty, $v:expr) => {{ let v: $ty = $v; Slot::native(Tensor::from_array((shape.to_vec(),vec![v;n]))?.into_dyn()) }}; }
    let slot = match dtype {
        DType::Float32 => { let v = value.as_f64().context("Expected number")? as f32; ensure!(v.is_finite(),"Non-finite fill"); fill!(f32,v) }
        DType::Float64 => { let v=value.as_f64().context("Expected number")?; ensure!(v.is_finite(),"Non-finite fill");fill!(f64,v) }
        DType::Float16 => { let v=half::f16::from_f64(value.as_f64().context("Expected number")?);ensure!(v.is_finite(),"Non-finite fill");fill!(half::f16,v) }
        DType::Bfloat16 => { let v=half::bf16::from_f64(value.as_f64().context("Expected number")?);ensure!(v.is_finite(),"Non-finite fill");fill!(half::bf16,v) }
        DType::Int8 => fill!(i8,i8::try_from(value.as_i64().context("Expected int8")?)?),
        DType::Uint8 => fill!(u8,u8::try_from(value.as_u64().context("Expected uint8")?)?),
        DType::Int64 => fill!(i64,value.as_i64().context("Expected int64")?),
        DType::Int32 => fill!(i32,i32::try_from(value.as_i64().context("Expected int32")?)?),
        DType::Bool => fill!(bool,value.as_bool().context("Expected bool")?),
        _ => bail!("Fill supports numeric tensors"),
    };

    Ok(slot)
}

fn int_array(slot:&Slot)->Result<ArrayD<i64>>{
    let (shape,data)=slot.cpu_tensor()?.try_extract_tensor::<i64>()?;
    ensure!(dims(shape)?<=crate::MAX_TENSOR_ELEMENTS,"CPU materialization limit");
    Ok(ArrayD::from_shape_vec(IxDyn(&shape.iter().map(|&x|x as usize).collect::<Vec<_>>()),data.to_vec())?)
}
fn float_scalar(slot:&Slot)->Result<f32>{
    let (_,data)=slot.cpu_tensor()?.try_extract_tensor::<f32>()?;
    ensure!(data.len()==1&&data[0].is_finite(),"Expected finite float32 scalar");Ok(data[0])
}
fn shape_value(slot:&Slot)->Result<Vec<usize>>{
    let (shape,data)=slot.cpu_tensor()?.try_extract_tensor::<i64>()?;
    ensure!(shape.len()==1&&data.len()<=8,"Expected rank-one shape tensor");
    let shape=data.iter().map(|&v|usize::try_from(v).context("Negative or overflowing shape")).collect::<Result<Vec<_>>>()?;
    check_shape(&shape)?;Ok(shape)
}
fn broadcast_shape(a:&[usize],b:&[usize])->Result<Vec<usize>>{
    let rank=a.len().max(b.len());let mut shape=vec![1;rank];
    for i in 0..rank{
        let x=a.len().checked_sub(i+1).map(|j|a[j]).unwrap_or(1);
        let y=b.len().checked_sub(i+1).map(|j|b[j]).unwrap_or(1);
        ensure!(x==y||x==1||y==1,"Incompatible broadcast shape");
        shape[rank-i-1]=if x==1{y}else{x};
    }
    check_shape(&shape)?;Ok(shape)
}
fn reshape_slot(slot:&Slot,shape:&[usize])->Result<Slot>{
    let n=check_shape(shape)?;let t=slot.cpu_tensor()?;
    macro_rules! typed{($ty:ty)=>{
        if let Ok((_,data))=t.try_extract_tensor::<$ty>(){
            ensure!(data.len()==n,"Reshape element count mismatch");
            return Ok(Slot::native(Tensor::from_array((shape.to_vec(),data.to_vec()))?.into_dyn()));
        }
    }}
    typed!(f32);typed!(f64);typed!(half::f16);typed!(half::bf16);typed!(i64);typed!(i32);typed!(i8);typed!(u8);typed!(bool);
    bail!("Unsupported reshape dtype")
}
fn gather_slot(slot:&Slot,idx:&[i64],axis:usize)->Result<Slot>{
    let t=slot.cpu_tensor()?;
    let ort::value::ValueType::Tensor{shape,..}=t.dtype()else{bail!("Expected dense tensor")};
    ensure!(dims(shape)?<=crate::MAX_TENSOR_ELEMENTS&&axis<shape.len(),"Gather shape/axis limit");
    let mut shape=shape.iter().map(|&x|x as usize).collect::<Vec<_>>();
    let len=shape[axis] as i64;
    let indices=idx.iter().map(|&v|{
        let i=if v<0{v.checked_add(len).context("Gather index overflow")?}else{v};
        ensure!(i>=0&&i<len,"Gather index out of bounds");Ok(i as usize)
    }).collect::<Result<Vec<_>>>()?;
    let original=shape.clone();shape[axis]=indices.len();check_shape(&shape)?;
    macro_rules! typed{($ty:ty)=>{
        if let Ok((_,data))=t.try_extract_tensor::<$ty>(){
            let arr=ArrayD::from_shape_vec(IxDyn(&original),data.to_vec())?;
            if indices.is_empty(){
                return Ok(Slot::native(Tensor::from_array((shape.clone(),Vec::<$ty>::new()))?.into_dyn()));
            }
            let selected=arr.select(Axis(axis),&indices);
            return Ok(Slot::native(Tensor::from_array(selected)?.into_dyn()));
        }
    }}
    typed!(f32);typed!(f64);typed!(half::f16);typed!(half::bf16);typed!(i64);typed!(i32);typed!(i8);typed!(u8);typed!(bool);
    bail!("Unsupported gather dtype")
}
