//! One deployment per process; the platform owns routing and replica lifecycle.
use std::{collections::HashMap, net::SocketAddr, path::PathBuf, sync::{Arc, Mutex}, time::Instant};
use anyhow::{Context, Result, bail};
use axum::{Router, extract::{DefaultBodyLimit, State}, http::{HeaderMap, StatusCode}, response::{IntoResponse, Response}, routing::{get, post}, Json};
use clap::Parser;
use ipxml_engine::{PipelineRunner, load_bundle, load_project, parse_inputs, json_outputs};
use ipxml_schema::IpxmlApp;
use serde_json::{Value, json};
use tokio::sync::Semaphore;

#[derive(Parser)]
#[command(name = "ipxml-serve", about = "Serve a trusted IPXml deployment using persistent ONNX sessions")]
struct Args {
    #[arg(long, conflicts_with = "manifest", required_unless_present = "manifest")]
    bundle: Option<PathBuf>,
    /// YAML manifest; model files remain on disk for external-data support.
    #[arg(long, conflicts_with = "bundle")]
    manifest: Option<PathBuf>,
    /// Root of a staged repository, if separate from the manifest.
    #[arg(long, requires = "manifest")]
    artifact_root: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: SocketAddr,
    #[arg(long, default_value_t = 1)]
    workers: usize,
    #[arg(long, default_value_t = 1)]
    threads: usize,
    #[arg(long, default_value_t = 8 * 1024 * 1024)]
    max_body_bytes: usize,
}

struct Deployment {
    app: IpxmlApp,
    labels: HashMap<String, Vec<String>>,
    signatures: Value,
    pool: Mutex<Vec<PipelineRunner>>,
    permits: Arc<Semaphore>,
    workers: usize,
    api_key: String,
    started: Instant,
}

fn error(status: StatusCode, code: &str, message: &str) -> Response {
    (status, Json(json!({"error": {"code": code, "message": message}}))).into_response()
}

fn authorized(headers: &HeaderMap, key: &str) -> bool {
    let Some(provided) = headers.get("authorization").and_then(|h| h.to_str().ok()).and_then(|s| s.strip_prefix("Bearer ")) else { return false };
    if provided.len() != key.len() { return false; }
    provided.bytes().zip(key.bytes()).fold(0u8, |acc, (a,b)| acc | (a ^ b)) == 0
}

async fn live() -> Json<Value> {
    Json(json!({"status":"alive"}))
}

async fn ready(State(state): State<Arc<Deployment>>) -> Response {
    if state.permits.is_closed() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "not_ready", "Deployment requires restart");
    }
    Json(json!({"status":"ready"})).into_response()
}

async fn metadata(State(state): State<Arc<Deployment>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.api_key) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized", "Valid deployment bearer token required");
    }
    Json(json!({
        "api_version": "1",
        "name": state.app.name,
        "version": state.app.version,
        "inputs": state.app.inputs,
        "outputs": state.app.outputs,
        "models": state.signatures,
        "workers": state.workers,
        "available_workers": state.permits.available_permits(),
        "uptime_seconds": state.started.elapsed().as_secs()
    })).into_response()
}

async fn predict(State(state): State<Arc<Deployment>>, headers: HeaderMap, body: axum::body::Bytes) -> Response {
    if !authorized(&headers, &state.api_key) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized", "Valid deployment bearer token required");
    }
    let request_start = Instant::now();
    let permit = match state.permits.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            let mut response = error(StatusCode::SERVICE_UNAVAILABLE, "capacity_exhausted", "No warm worker is available; retry via the deployment gateway");
            response.headers_mut().insert("retry-after", axum::http::HeaderValue::from_static("1"));
            return response;
        }
    };

    let recovery = state.clone();
    let result = tokio::task::spawn_blocking(move || -> Response {
        let _permit = permit;
        let raw = match std::str::from_utf8(&body) {
            Ok(raw) => raw,
            Err(_) => return error(StatusCode::BAD_REQUEST, "invalid_input", "Request must be UTF-8 JSON"),
        };
        let inputs = match parse_inputs(&state.app, raw) {
            Ok(inputs) => inputs,
            Err(_) => return error(StatusCode::BAD_REQUEST, "invalid_input", "Input does not match deployment schema"),
        };
        let mut runner = match state.pool.lock() {
            Ok(mut pool) => match pool.pop() {
                Some(runner) => runner,
                None => return error(StatusCode::SERVICE_UNAVAILABLE, "not_ready", "No healthy worker"),
            },
            Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE, "not_ready", "Worker pool unavailable"),
        };

        let report = runner.run_profiled(&state.app, &inputs, &state.labels);
        if let Ok(mut pool) = state.pool.lock() { pool.push(runner); }
        else { state.permits.close(); }

        match report {
            Ok(report) => match json_outputs(report.outputs) {
                Ok(outputs) => Json(json!({
                    "outputs": outputs,
                    "timing": {
                        "total_ms": report.total_ms,
                        "request_ms": request_start.elapsed().as_secs_f64() * 1000.0,
                        "postprocess_ms": report.postprocess_ms,
                        "stages": report.stages
                    }
                })).into_response(),
                Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "output_error", "Model output could not be serialized"),
            },
            Err(_) => error(StatusCode::UNPROCESSABLE_ENTITY, "inference_failed", "Model rejected the supplied inputs or execution failed"),
        }
    }).await;

    match result {
        Ok(response) => response,
        Err(_) => {
            recovery.permits.close();
            error(StatusCode::INTERNAL_SERVER_ERROR, "worker_failed", "Worker failed")
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if !(1..=16).contains(&args.workers) || !(1..=128).contains(&args.threads) {
        bail!("workers must be 1..=16 and threads must be 1..=128");
    }
    if !(1024..=64 * 1024 * 1024).contains(&args.max_body_bytes) {
        bail!("max-body-bytes must be 1024..=67108864");
    }
    let api_key = std::env::var("IPXML_API_KEY").context("Set IPXML_API_KEY to a deployment-specific bearer secret")?;
    if api_key.len() < 32 || !api_key.bytes().all(|b| b.is_ascii_graphic()) {
        bail!("IPXML_API_KEY must contain at least 32 printable non-space ASCII characters");
    }
    let started = Instant::now();
    let mut definition = match (&args.bundle, &args.manifest) {
        (Some(bundle), None) => load_bundle(bundle)?,
        (None, Some(manifest)) => load_project(manifest, args.artifact_root.as_deref())?,
        _ => bail!("Specify one bundle or manifest"),
    };
    let mut pool = Vec::with_capacity(args.workers);
    let first = PipelineRunner::from_entries(&definition.models, Some(args.threads))?;
    first.complete_manifest(&mut definition.app)?;
    let signatures = first.signatures();
    pool.push(first);
    for _ in 1..args.workers {
        pool.push(PipelineRunner::from_entries(&definition.models, Some(args.threads))?);
    }
    let state = Arc::new(Deployment {
        app: definition.app,
        labels: definition.labels,
        signatures,
        pool: Mutex::new(pool),
        permits: Arc::new(Semaphore::new(args.workers)),
        workers: args.workers,
        api_key,
        started,
    });
    let router = Router::new()
        .route("/health/live", get(live))
        .route("/health/ready", get(ready))
        .route("/v1/metadata", get(metadata))
        .route("/v1/predict", post(predict))
        .layer(DefaultBodyLimit::max(args.max_body_bytes))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(args.bind).await?;
    eprintln!("IPXml deployment ready on {} in {:.1} ms", listener.local_addr()?, started.elapsed().as_secs_f64() * 1000.0);
    axum::serve(listener, router).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checks_bearer_token() {
        let mut headers = HeaderMap::new();
        assert!(!authorized(&headers, "secret"));
        headers.insert("authorization", "Bearer wrong!".parse().unwrap());
        assert!(!authorized(&headers, "secret"));
        headers.insert("authorization", "Bearer secret".parse().unwrap());
        assert!(authorized(&headers, "secret"));
    }
}
