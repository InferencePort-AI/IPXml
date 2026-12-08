use std::{collections::HashMap, path::{Path, PathBuf}};
use ipxml_bundle::{read_ipxml_from_bundle, read_model_from_bundle, read_asset_from_bundle};
use ipxml_schema::{IpxmlApp, load_ipxml_from_str};
use crate::ModelEntry;

pub struct BundleDefinition {
    pub app: IpxmlApp,
    pub models: Vec<ModelEntry>,
    pub labels: HashMap<String, Vec<String>>,
}

pub fn load_bundle(bundle: &Path) -> anyhow::Result<BundleDefinition> {
    let bundle = bundle.to_path_buf();
    let app = load_ipxml_from_str(&read_ipxml_from_bundle(&bundle)?)?;
    ipxml_schema::validate_app(&app).map_err(anyhow::Error::msg)?;
    let resolved = resolve_models(&app)?;
    let mut models = Vec::new();
    // Limit aggregate model bytes; individual limits are enforced by the bundle reader.
    let mut total: usize = 0;
    for model in resolved {
        let bytes = read_model_from_bundle(&bundle, &model.path)?;
        total = total.checked_add(bytes.len()).ok_or_else(|| anyhow::anyhow!("Model size overflow"))?;
        if total > 1024 * 1024 * 1024 { return Err(anyhow::anyhow!("Aggregate model byte limit exceeded")); }
        models.push(ModelEntry { id: model.id, bytes, inputs: model.inputs, when: model.when, rules: model.rules });
    }
    let labels = load_labels_from_bundle(&bundle, &app)?;
    Ok(BundleDefinition { app, models, labels })
}

fn load_labels_from_bundle(
    bundle: &PathBuf,
    app: &ipxml_schema::IpxmlApp,
) -> anyhow::Result<HashMap<String, Vec<String>>> {
    let mut map = HashMap::new();
    for output in &app.outputs {
        if let Some(labels) = &output.labels {
            if let Some(inline) = &labels.inline {
                map.insert(output.id.clone(), inline.clone());
            } else if let Some(path) = &labels.path {
                let bytes = read_asset_from_bundle(bundle, path)?;
                let text = String::from_utf8(bytes)?;
                let trimmed = text.trim_start();
                let list = if trimmed.starts_with('[') {
                    serde_json::from_str::<Vec<String>>(trimmed)?
                } else {
                    text.lines()
                        .map(|line| line.trim().to_string())
                        .filter(|line| !line.is_empty())
                        .collect::<Vec<_>>()
                };
                map.insert(output.id.clone(), list);
            }
        }
    }
    Ok(map)
}

#[derive(Debug, Clone)]
struct ModelResolved {
    id: String,
    path: String,
    inputs: Option<Vec<ipxml_schema::ModelInputBinding>>,
    when: Option<String>,
    rules: Option<Vec<ipxml_schema::RuleSpec>>,
}

fn resolve_models(app: &ipxml_schema::IpxmlApp) -> anyhow::Result<Vec<ModelResolved>> {
    if let Some(models) = &app.models {
        if models.is_empty() {
            return Err(anyhow::anyhow!("models is empty"));
        }
        let mut resolved = Vec::new();
        for (idx, model) in models.iter().enumerate() {
            let id = model
                .id
                .clone()
                .unwrap_or_else(|| format!("model_{}", idx + 1));
            resolved.push(ModelResolved {
                id,
                path: model.path.clone(),
                inputs: model.inputs.clone(),
                when: model.when.clone(),
                rules: model.rules.clone(),
            });
        }
        return Ok(resolved);
    }

    if let Some(model) = &app.model {
        let id = model.id.clone().unwrap_or_else(|| "model".to_string());
        return Ok(vec![ModelResolved {
            id,
            path: model.path.clone(),
            inputs: model.inputs.clone(),
            when: model.when.clone(),
            rules: model.rules.clone(),
        }]);
    }

    Err(anyhow::anyhow!(
        "No model defined. Provide `model` or `models` in the schema."
    ))
}

