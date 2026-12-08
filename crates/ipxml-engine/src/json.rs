use std::collections::HashMap;
use anyhow::{anyhow, bail, Context};
use ipxml_schema::IpxmlApp;
use ipxml_ui_core::{InputValue, OutputValue};
use serde_json::{Value, json};
use crate::bounded_elements;
use base64::{Engine as _, engine::general_purpose::STANDARD};

pub fn finite_number(text: &str) -> Option<f64> {
    text.parse::<f64>().ok().filter(|n| n.is_finite() && (*n as f32).is_finite())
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
        let converted = if kind == "image" && value.as_object().is_some_and(|obj| obj.contains_key("base64")) {
            let obj = value.as_object().unwrap();
            if obj.len() != 1 { bail!("Image input must contain only base64"); }
            let encoded = obj["base64"].as_str().context("Expected base64 image data")?;
            if encoded.len() > 12 * 1024 * 1024 { bail!("Encoded image exceeds limit"); }
            let bytes = STANDARD.decode(encoded).context("Invalid base64 image")?;
            if bytes.is_empty() || bytes.len() > 8 * 1024 * 1024 { bail!("Image exceeds byte limit or is empty"); }
            InputValue::ImageBytes(bytes)
        } else if let Some(tensor) = value.as_object() {
            if tensor.keys().any(|k| !matches!(k.as_str(), "shape" | "data" | "dtype")) ||
                tensor.get("dtype").is_some_and(|v| v.as_str() != Some("float32")) {
                bail!("Expected a float32 tensor object with shape and data");
            }
            let dims = tensor.get("shape").and_then(Value::as_array).context("Tensor shape must be an array")?;
            let shape = dims.iter().map(|d| d.as_u64().and_then(|n| usize::try_from(n).ok()).context("Invalid tensor dimension")).collect::<anyhow::Result<Vec<_>>>()?;
            let count = bounded_elements(&shape)?;
            let data = tensor.get("data").and_then(Value::as_array).context("Tensor data must be an array")?;
            if count != data.len() { bail!("Tensor shape and data length differ"); }
            InputValue::Tensor { shape, data: data.iter().map(|v| json_number(v).map(|n| n as f32)).collect::<anyhow::Result<Vec<_>>>()? }
        } else if spec.fields.is_some() || matches!(kind.as_str(), "number_list" | "number_vector" | "vector" | "tensor") {
            let arr = value.as_array().context("Expected a numeric array")?;
            if arr.len() > crate::MAX_TENSOR_ELEMENTS { bail!("Too many vector values"); }
            if let Some(fields) = &spec.fields {
                if fields.len() != arr.len() { bail!("Incorrect field count for {}", spec.id); }
            }
            if let Some(shape) = spec.tensor.as_ref().and_then(|t| t.shape.as_ref()) {
                let count = shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).context("Tensor shape overflow")?;
                if !shape.contains(&0) && count != arr.len() { bail!("Incorrect tensor element count for {}", spec.id); }
            }
            InputValue::NumberList(arr.iter().map(json_number).collect::<anyhow::Result<Vec<_>>>()?)
        } else {
            match kind.as_str() {
                "number" | "float" | "int" | "integer" => InputValue::Number(json_number(value)?),
                "bool" | "boolean" | "checkbox" => InputValue::Bool(value.as_bool().context("Expected boolean")?),
                "text" | "string" | "textarea" => InputValue::Text(value.as_str().context("Expected text control")?.to_string()),
                "multiple_choice" => {
                    let choice = value.as_str().context("Expected a choice")?;
                    if !spec.choices.as_ref().is_some_and(|choices| choices.iter().any(|c| c.value.as_deref().unwrap_or(&c.id) == choice)) { bail!("Invalid choice"); }
                    InputValue::Choice(choice.into())
                },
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
            OutputValue::Tensor { shape, data } => {
                if bounded_elements(&shape)? != data.len() || data.iter().any(|v| !v.is_finite()) { bail!("Invalid output tensor: {id}"); }
                json!({"dtype": "float32", "shape": shape, "data": data})
            },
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


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accepts_inline_images_without_filesystem_paths() {
        let app = ipxml_schema::load_ipxml_from_str("name: Test\nmodel: {path: a.onnx}\ninputs:\n - {id: x, label: X, type: image}\n").unwrap();
        let values = parse_inputs(&app, r#"{"x":{"base64":"AQID"}}"#).unwrap();
        assert!(matches!(&values["x"], InputValue::ImageBytes(data) if data == &[1,2,3]));
        assert!(parse_inputs(&app, r#"{"x":"/etc/passwd"}"#).is_err());
        assert!(parse_inputs(&app, r#"{"x":{"base64":"???"}}"#).is_err());
    }
    #[test]
    fn accepts_explicit_dynamic_tensor() {
        let app = ipxml_schema::load_ipxml_from_str("name: Test\nmodel: {path: a.onnx}\ninputs:\n - {id: x, label: X, type: tensor}\n").unwrap();
        let values = parse_inputs(&app, r#"{"x":{"shape":[2,2],"data":[1,2,3,4]}}"#).unwrap();
        assert!(matches!(&values["x"], InputValue::Tensor { shape, .. } if shape == &[2,2]));
        assert!(parse_inputs(&app, r#"{"x":{"shape":[2,2],"data":[1]}}"#).is_err());
        assert!(parse_inputs(&app, r#"{"x":{"shape":[99999999999,2],"data":[]}}"#).is_err());
    }
}
