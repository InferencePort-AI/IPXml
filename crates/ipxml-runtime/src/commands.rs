//! Developer-facing helper commands: info, template, bench and init.
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, bail, ensure};
use ipxml_engine::{ModelEntry, PipelineRunner};
use ipxml_schema::{InputSpec, IpxmlApp};
use ort::session::Session;
use serde_json::{Value, json};

/// Read a JSON/text source: a file path, or `-` for standard input.
pub fn read_source(path: &Path) -> anyhow::Result<String> {
    if path.as_os_str() == "-" {
        let mut text = String::new();
        std::io::stdin().take(64 * 1024 * 1024).read_to_string(&mut text).context("read standard input")?;
        Ok(text)
    } else {
        std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))
    }
}

/// Write to a file (never overwriting) or standard output.
pub fn write_output(out: Option<&Path>, text: &str) -> anyhow::Result<()> {
    match out {
        Some(path) => {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(path)
                .with_context(|| format!("create {} (existing files are never overwritten)", path.display()))?;
            file.write_all(text.as_bytes())?;
            file.write_all(b"\n")?;
        }
        None => println!("{text}"),
    }
    Ok(())
}

/// An example request body for `predict`, built from the manifest.
pub fn template_for(app: &IpxmlApp) -> Value {
    let mut map = serde_json::Map::new();
    for spec in &app.inputs {
        map.insert(spec.id.clone(), template_value(spec));
    }
    Value::Object(map)
}

fn template_value(spec: &InputSpec) -> Value {
    let kind = spec.kind.trim().to_ascii_lowercase();
    if let Some(fields) = &spec.fields {
        return json!(fields.iter().map(|f| f.default.unwrap_or(0.0)).collect::<Vec<_>>());
    }
    match kind.as_str() {
        "number" | "float" | "int" | "integer" => json!(0),
        "bool" | "boolean" | "checkbox" => json!(false),
        "text" | "string" | "textarea" => json!(""),
        "multiple_choice" => spec.choices.as_ref().and_then(|c| c.first())
            .map(|c| json!(c.value.clone().unwrap_or_else(|| c.id.clone()))).unwrap_or(json!("")),
        "image" => json!({"base64": "<base64-encoded image bytes>"}),
        _ => {
            let shape = spec.tensor.as_ref().and_then(|t| t.shape.clone()).unwrap_or_default();
            let count = shape.iter().try_fold(1usize, |a, b| a.checked_mul((*b).max(1))).unwrap_or(1).clamp(1, 4096);
            json!(vec![0; count])
        }
    }
}

/// Human-readable model signatures for a bundle.
pub fn describe_models(models: &[ModelEntry]) -> anyhow::Result<Vec<Value>> {
    models.iter().map(|m| {
        let session = Session::builder()?.commit_from_memory(&m.bytes).context("load ONNX model")?;
        let sig = |outlets: &[ort::value::Outlet]| outlets.iter().map(|o| {
            let (ty, shape) = match o.dtype() {
                ort::value::ValueType::Tensor { ty, shape, .. } => (format!("{ty:?}").to_ascii_lowercase(), Some(shape.to_vec())),
                other => (format!("{other:?}"), None),
            };
            json!({"name": o.name(), "type": ty, "shape": shape})
        }).collect::<Vec<_>>();
        Ok(json!({"id": m.id, "bytes": m.bytes.len(), "inputs": sig(session.inputs()), "outputs": sig(session.outputs())}))
    }).collect()
}

pub fn render_info(app: &IpxmlApp, models: &[Value], bundle_bytes: Option<u64>) -> String {
    let mut s = format!("{} {}\n", app.name, app.version.as_deref().map(|v| format!("v{v}")).unwrap_or_default());
    if let Some(b) = bundle_bytes { s += &format!("  bundle size : {}\n", human_bytes(b)); }
    s += &format!("  models      : {}\n", models.len());
    for m in models {
        s += &format!("    - {} ({})\n", m["id"].as_str().unwrap_or("?"), human_bytes(m["bytes"].as_u64().unwrap_or(0)));
        for dir in ["inputs", "outputs"] {
            for o in m[dir].as_array().into_iter().flatten() {
                s += &format!("        {:<7} {} : {}\n", &dir[..dir.len() - 1], o["name"].as_str().unwrap_or("?"), describe_tensor(o));
            }
        }
    }
    s += &format!("  inputs      : {}\n", app.inputs.len());
    for i in &app.inputs { s += &format!("    - {} [{}] {}\n", i.id, i.kind, i.label); }
    s += &format!("  outputs     : {}\n", app.outputs.len());
    for o in &app.outputs { s += &format!("    - {} [{}] {}\n", o.id, o.kind, o.label); }
    s
}

fn describe_tensor(o: &Value) -> String {
    let ty = o["type"].as_str().unwrap_or("?");
    match o["shape"].as_array() {
        // Dynamic dimensions are reported as -1 by ONNX Runtime.
        Some(dims) => format!("{ty}[{}]", dims.iter().map(|d| match d.as_i64() { Some(n) if n >= 0 => n.to_string(), _ => "?".into() }).collect::<Vec<_>>().join(", ")),
        None => ty.to_string(),
    }
}

pub fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 { v /= 1024.0; u += 1; }
    if u == 0 { format!("{n} B") } else { format!("{v:.1} {}", UNITS[u]) }
}

/// Latency statistics in milliseconds.
pub fn stats(samples: &mut [f64]) -> Value {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let pct = |p: f64| samples[(((n - 1) as f64) * p).round() as usize];
    let mean = samples.iter().sum::<f64>() / n as f64;
    json!({"runs": n, "mean_ms": mean, "min_ms": samples[0], "p50_ms": pct(0.5), "p95_ms": pct(0.95), "p99_ms": pct(0.99), "max_ms": samples[n - 1],
           "throughput_per_s": if mean > 0.0 { 1000.0 / mean } else { f64::INFINITY }})
}

pub fn bench(
    runner: &mut PipelineRunner, app: &IpxmlApp, input_json: &str,
    labels: &HashMap<String, Vec<String>>, warmup: usize, iterations: usize,
) -> anyhow::Result<Value> {
    ensure!(iterations > 0 && iterations <= 1_000_000, "--iterations must be between 1 and 1000000");
    ensure!(warmup <= 100_000, "--warmup is too large");
    let values = ipxml_engine::parse_inputs(app, input_json)?;
    for _ in 0..warmup { runner.run(app, &values, labels)?; }
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t = Instant::now();
        runner.run(app, &values, labels)?;
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(stats(&mut samples))
}

/// Generate a starter manifest for an ONNX model. Input/output kinds are inferred from the graph.
pub fn init_manifest(model: &Path, name: Option<String>) -> anyhow::Result<(PathBuf, String)> {
    ensure!(model.is_file(), "{} is not a file", model.display());
    ensure!(model.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")), "Expected an .onnx file");
    let file_name = model.file_name().and_then(|n| n.to_str()).context("model file name must be UTF-8")?.to_string();
    let stem = model.file_stem().and_then(|n| n.to_str()).unwrap_or("model").to_string();
    let mut app = IpxmlApp {
        name: name.unwrap_or_else(|| stem.clone()),
        version: Some("0.1.0".into()),
        model: Some(ipxml_schema::ModelSpec { id: None, path: file_name, inputs: None, rules: None, when: None }),
        models: None,
        inputs: vec![],
        outputs: vec![],
        layout: Default::default(),
    };
    let entry = ModelEntry { id: "model".into(), bytes: std::fs::read(model)?, file: None, inputs: None, when: None, rules: None };
    crate::infer_missing_io(&mut app, &[entry])?;
    let target = model.with_file_name(format!("{stem}.ipxml"));
    ensure!(!target.exists(), "{} already exists; refusing to overwrite", target.display());
    Ok((target, serde_yaml::to_string(&strip_nulls(serde_json::to_value(&app)?)).map_err(|e| anyhow::anyhow!(e))?))
}

fn strip_nulls(v: Value) -> Value {
    match v {
        Value::Object(m) => Value::Object(m.into_iter().filter(|(_, v)| !v.is_null()).map(|(k, v)| (k, strip_nulls(v))).collect()),
        Value::Array(a) => Value::Array(a.into_iter().map(strip_nulls).collect()),
        other => other,
    }
}

/// Split JSON-lines input into non-empty lines.
pub fn jsonl_lines(text: &str) -> anyhow::Result<Vec<&str>> {
    let lines: Vec<_> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if lines.is_empty() { bail!("No input records"); }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app() -> IpxmlApp {
        ipxml_schema::load_ipxml_from_str(
            "name: T\nmodel: {path: a.onnx}\ninputs:\n - {id: v, label: V, type: number_list, fields: [{id: a, label: A, default: 2}, {id: b, label: B}]}\n - {id: c, label: C, type: multiple_choice, choices: [{id: x, label: X, value: ex}]}\n - {id: t, label: T, type: text}\n",
        ).unwrap()
    }

    #[test]
    fn template_uses_defaults_and_choices() {
        let t = template_for(&app());
        assert_eq!(t, json!({"v": [2.0, 0.0], "c": "ex", "t": ""}));
        // A template must be accepted by the input parser.
        assert!(ipxml_engine::parse_inputs(&app(), &t.to_string()).is_ok());
    }

    #[test]
    fn stats_are_ordered() {
        let mut s = vec![5.0, 1.0, 3.0, 2.0, 4.0];
        let v = stats(&mut s);
        assert_eq!(v["min_ms"], 1.0);
        assert_eq!(v["p50_ms"], 3.0);
        assert_eq!(v["max_ms"], 5.0);
        assert_eq!(v["mean_ms"], 3.0);
    }

    #[test]
    fn nulls_are_stripped_recursively() {
        assert_eq!(strip_nulls(json!({"a": null, "b": [{"c": null, "d": 1}]})), json!({"b": [{"d": 1}]}));
    }

    #[test]
    fn bytes_are_humanised() {
        assert_eq!(human_bytes(10), "10 B");
        assert_eq!(human_bytes(2048), "2.0 KiB");
    }

    #[test]
    fn jsonl_skips_blank_lines() {
        assert_eq!(jsonl_lines("{}\n\n {} \n").unwrap().len(), 2);
        assert!(jsonl_lines("\n \n").is_err());
    }
}
