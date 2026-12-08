use std::{collections::HashMap, fs, io::Write, path::PathBuf, sync::atomic::{AtomicU64, Ordering}};
use anyhow::{anyhow, bail, Context};
use ipxml_schema::IpxmlApp;
use ipxml_ui_core::{InputValue, OutputValue};
use serde_json::{Value, json};

pub fn finite_number(text: &str) -> Option<f64> {
    text.parse::<f64>().ok().filter(|n| n.is_finite() && (*n as f32).is_finite())
}

pub fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
        .replace('"', "&quot;").replace('\'', "&#39;")
}

fn json_number(value: &Value) -> anyhow::Result<f64> {
    value.as_f64().filter(|n| n.is_finite() && (*n as f32).is_finite())
        .ok_or_else(|| anyhow!("Expected a finite float32-compatible number"))
}

pub fn parse_inputs(app: &IpxmlApp, json: &str) -> anyhow::Result<HashMap<String, InputValue>> {
    let raw: Value = serde_json::from_str(json)?;
    let raw = raw.as_object().context("Expected a JSON object keyed by manifest input id")?;
    for id in raw.keys() {
        if !app.inputs.iter().any(|spec| &spec.id == id) { bail!("Unknown input: {id}"); }
    }
    let mut values = HashMap::new();
    for spec in &app.inputs {
        let value = raw.get(&spec.id).with_context(|| format!("Missing input: {}", spec.id))?;
        let kind = spec.kind.trim().to_ascii_lowercase();
        let converted = if spec.fields.is_some() || matches!(kind.as_str(), "number_list" | "number_vector" | "vector") {
            let arr = value.as_array().context("Expected a numeric array")?;
            if arr.len() > 65_536 { bail!("Too many vector values"); }
            if let Some(fields) = &spec.fields {
                if fields.len() != arr.len() { bail!("Incorrect field count for {}", spec.id); }
            }
            if let Some(shape) = spec.tensor.as_ref().and_then(|t| t.shape.as_ref()) {
                let count = shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).context("Tensor shape overflow")?;
                if count != arr.len() { bail!("Incorrect tensor element count for {}", spec.id); }
            }
            InputValue::NumberList(arr.iter().map(json_number).collect::<anyhow::Result<Vec<_>>>()?)
        } else {
            match kind.as_str() {
                "number" | "float" | "int" | "integer" => InputValue::Number(json_number(value)?),
                "bool" | "boolean" | "checkbox" => InputValue::Bool(value.as_bool().context("Expected boolean")?),
                _ => bail!("Predict currently supports numeric and boolean inputs only: {}", spec.id),
            }
        };
        values.insert(spec.id.clone(), converted);
    }
    Ok(values)
}

pub fn json_outputs(outputs: HashMap<String, OutputValue>) -> anyhow::Result<Value> {
    let mut result = serde_json::Map::new();
    for (id, output) in outputs {
        let value = match output {
            OutputValue::Number(n) if n.is_finite() => json!(n),
            OutputValue::Number(_) => bail!("Non-finite model output: {id}"),
            OutputValue::Text(s) => json!(s),
            OutputValue::ClassScores(scores) => {
                if scores.iter().any(|(_, n)| !n.is_finite()) { bail!("Non-finite class score: {id}"); }
                json!(scores.into_iter().map(|(label, score)| json!({"label":label,"score":score})).collect::<Vec<_>>())
            }
            _ => bail!("Media output is not supported by predict: {id}"),
        };
        result.insert(id, value);
    }
    Ok(Value::Object(result))
}

#[derive(Default)]
pub struct Uploads {
    dir: Option<PathBuf>,
    count: u32,
}

static NEXT: AtomicU64 = AtomicU64::new(0);

impl Uploads {
    pub fn write(&mut self, bytes: &[u8], filename: &str) -> anyhow::Result<String> {
        if self.count >= 32 { bail!("Too many uploads"); }
        if self.dir.is_none() {
            let mut made = None;
            for _ in 0..32 {
                let seq = NEXT.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!("ipxml-{}-{seq}", std::process::id()));
                let mut builder = fs::DirBuilder::new();
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt;
                    builder.mode(0o700);
                }
                match builder.create(&path) {
                    Ok(()) => { made = Some(path); break; }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(e.into()),
                }
            }
            self.dir = Some(made.context("Unable to create private upload directory")?);
        }
        let ext = filename.rsplit_once('.').map(|(_, ext)| ext)
            .filter(|ext| !ext.is_empty() && ext.len() <= 10 && ext.bytes().all(|b| b.is_ascii_alphanumeric()))
            .unwrap_or("bin");
        let path = self.dir.as_ref().unwrap().join(format!("upload-{}.{ext}", self.count));
        self.count += 1;
        let mut file = fs::OpenOptions::new().create_new(true).write(true).open(&path)?;
        file.write_all(bytes)?;
        Ok(path.to_string_lossy().into_owned())
    }
}

impl Drop for Uploads {
    fn drop(&mut self) {
        if let Some(dir) = &self.dir { let _ = fs::remove_dir_all(dir); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn html_is_escaped() {
        assert_eq!(escape("<&\"'>"), "&lt;&amp;&quot;&#39;&gt;");
    }
    #[test]
    fn strict_json_vector() {
        let app = ipxml_schema::load_ipxml_from_str("name: Test\nmodel: {path: a.onnx}\ninputs:\n - {id: x, label: X, type: number_list, tensor: {shape: [1, 2]}}\n").unwrap();
        assert!(parse_inputs(&app, r#"{"x":[1,2]}"#).is_ok());
        assert!(parse_inputs(&app, r#"{"x":[1]}"#).is_err());
        assert!(parse_inputs(&app, r#"{"x":[1,2],"other":0}"#).is_err());
    }
    #[test]
    fn uploads_are_removed() {
        let path = {
            let mut uploads = Uploads::default();
            let path = uploads.write(b"example", "../../unsafe.png").unwrap();
            assert!(PathBuf::from(&path).is_file());
            path
        };
        assert!(!PathBuf::from(path).exists());
    }
}
