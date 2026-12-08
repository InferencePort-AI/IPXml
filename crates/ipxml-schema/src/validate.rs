//! Semantic checks shared by the compiler and runtime.
use crate::{IpxmlApp, ModelSpec};
use std::collections::HashSet;

pub fn validate_relative_path(path: &str) -> Result<(), String> {
    // Use portable ZIP names, never host-specific or absolute paths.
    if path.is_empty() || path.contains(['\\', ':', '\0']) ||
        path.split('/').any(|part| part.is_empty() || part == "." || part == ".." ||
            part.ends_with(['.', ' ']) || part.chars().any(char::is_control)) ||
        path.eq_ignore_ascii_case("app.ipxml")
    {
        return Err(format!("Invalid portable asset path: {path:?}"));
    }
    Ok(())
}

pub fn validate_app(app: &IpxmlApp) -> Result<(), String> {
    if app.name.trim().is_empty() {
        return Err("Application name must not be empty".into());
    }
    let models: Vec<(&ModelSpec, String)> = match (&app.model, &app.models) {
        (Some(model), None) => vec![(model, model.id.clone().unwrap_or_else(|| "model".into()))],
        (None, Some(models)) if !models.is_empty() => models.iter().enumerate()
            .map(|(i, m)| (m, m.id.clone().unwrap_or_else(|| format!("model_{}", i + 1))))
            .collect(),
        _ => return Err("Specify exactly one model or a non-empty models list".into()),
    };
    let mut components = HashSet::new();
    let mut input_ids = HashSet::new();
    for input in &app.inputs {
        if input.id.trim().is_empty() || !components.insert(input.id.as_str()) {
            return Err(format!("Empty or duplicate component id: {:?}", input.id));
        }
        input_ids.insert(input.id.as_str());
        if let Some(fields) = &input.fields {
            let mut ids = HashSet::new();
            if fields.is_empty() || fields.iter().any(|f| f.id.trim().is_empty() || !ids.insert(&f.id)) {
                return Err(format!("Empty or duplicate numeric fields in {}", input.id));
            }
        }
        if let Some(media) = &input.media {
            if let Some(path) = &media.decode { validate_relative_path(path)?; }
        }
    }
    let mut previous = HashSet::new();
    for (model, id) in &models {
        if id.trim().is_empty() || id.contains(':') || previous.contains(id.as_str()) {
            return Err(format!("Invalid or duplicate model id: {id:?}"));
        }
        validate_relative_path(&model.path)?;
        if let Some(bindings) = &model.inputs {
            let mut names = HashSet::new();
            for binding in bindings {
                if binding.name.trim().is_empty() || !names.insert(&binding.name) {
                    return Err(format!("Empty or duplicate model input in {id}"));
                }
                if let Some(constant) = &binding.constant {
                    if !binding.source.is_empty() { return Err(format!("Binding {} must specify source or constant, not both", binding.name)); }
                    let count = constant.shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b));
                    if count != Some(constant.data.len()) || constant.data.is_empty() || constant.data.iter().any(|v| !v.is_finite()) {
                        return Err(format!("Invalid constant tensor for {}", binding.name));
                    }
                    continue;
                }
                if let Some((source, output)) = binding.source.split_once(':') {
                    if output.is_empty() || !previous.contains(source) {
                        return Err(format!("Model {id} must reference an earlier model output: {}", binding.source));
                    }
                } else if binding.source.is_empty() ||
                    (!app.inputs.is_empty() && !input_ids.contains(binding.source.as_str())) {
                    return Err(format!("Unknown input source in {id}: {}", binding.source));
                }
            }
        }
        previous.insert(id.as_str());
    }
    for output in &app.outputs {
        if output.id.trim().is_empty() || !components.insert(output.id.as_str()) {
            return Err(format!("Empty or duplicate component id: {:?}", output.id));
        }
        let passthrough = matches!(output.kind.as_str(), "audio" | "video") &&
            output.source.as_deref().is_some_and(|source| input_ids.contains(source));
        if !passthrough && (output.model.as_deref().is_some_and(|m| !previous.contains(m)) ||
            (models.len() > 1 && output.model.is_none())) {
            return Err(format!("Output {} must select a valid model", output.id));
        }
        if let Some(labels) = &output.labels {
            if labels.inline.is_some() && labels.path.is_some() {
                return Err(format!("Output {} specifies both inline labels and a label file", output.id));
            }
            if let Some(path) = &labels.path { validate_relative_path(path)?; }
        }
        if let Some(media) = &output.media {
            if let Some(path) = &media.decode { validate_relative_path(path)?; }
        }
    }
    for row in &app.layout.rows {
        for id in &row.components {
            if !components.contains(id.as_str()) {
                return Err(format!("Layout references unknown component: {id}"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_ipxml_from_str;

    #[test]
    fn portable_paths() {
        for bad in ["../secret", "/tmp/file", "C:/file", "x\\y", "a/../b", "app.ipxml", "a//b", "a/.", "a."] {
            assert!(validate_relative_path(bad).is_err(), "{bad}");
        }
        assert!(validate_relative_path("models/network.onnx").is_ok());
    }

    #[test]
    fn rejects_forward_dependencies_and_dual_model_declarations() {
        let source = "name: Demo\nmodels:\n - id: a\n   path: a.onnx\n   inputs:\n    - name: x\n      source: b:y\n - id: b\n   path: b.onnx\n";
        assert!(validate_app(&load_ipxml_from_str(source).unwrap()).is_err());
        let source = "name: Demo\nmodel:\n  path: a.onnx\nmodels:\n - path: b.onnx\n";
        assert!(validate_app(&load_ipxml_from_str(source).unwrap()).is_err());
    }

    #[test]
    fn rejects_duplicate_components_and_unknown_layout() {
        let source = "name: Demo\nmodel:\n  path: a.onnx\ninputs:\n - {id: x, label: X, type: number}\noutputs:\n - {id: x, label: X, type: number}\n";
        assert!(validate_app(&load_ipxml_from_str(source).unwrap()).is_err());
        let source = "name: Demo\nmodel:\n  path: a.onnx\nlayout:\n  rows:\n   - components: [missing]\n";
        assert!(validate_app(&load_ipxml_from_str(source).unwrap()).is_err());
    }
}
