//! One deployment per process; the platform owns routing and replica lifecycle.
#[path = "serve/metrics.rs"]
mod metrics;
use std::{collections::HashMap, net::SocketAddr, path::PathBuf, sync::{Arc, Mutex}, time::{Duration, Instant}};
use anyhow::{Context, Result, bail};
use axum::{Router, Extension, extract::{DefaultBodyLimit, Request, State}, http::{HeaderMap, HeaderValue, StatusCode, header}, middleware::{self, Next}, response::{IntoResponse, Response}, routing::{get, post}, Json};
use clap::Parser;
use ipxml_engine::{PipelineRunner, load_bundle, load_project, parse_inputs, json_outputs};
use ipxml_schema::IpxmlApp;
use ipxml_engine::recipe::{Recipe, RecipeRunner, read_recipe};
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use axum::response::sse::{Event, Sse, KeepAlive};
use std::sync::atomic::{AtomicBool, Ordering};
use std::convert::Infallible;

#[derive(Parser)]
#[command(name = "ipxml-serve", about = "Serve a trusted IPXml deployment using persistent ONNX sessions")]
struct Args {
    #[arg(long, conflicts_with_all = ["manifest", "recipe"], required_unless_present_any = ["manifest", "recipe"])]
    bundle: Option<PathBuf>,
    /// YAML manifest; model files remain on disk for external-data support.
    #[arg(long, conflicts_with_all = ["bundle", "recipe"])]
    manifest: Option<PathBuf>,
    /// Versioned typed inference recipe.
    #[arg(long, conflicts_with_all = ["bundle", "manifest"])]
    recipe: Option<PathBuf>,
    /// Verify the recipe and declared artifacts against a trusted content lock.
    #[arg(long, requires="recipe")]
    artifact_lock: Option<PathBuf>,
    /// Root of a staged repository, if separate from the manifest.
    #[arg(long, conflicts_with = "bundle")]
    artifact_root: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: SocketAddr,
    #[arg(long, default_value_t = 1)]
    workers: usize,
    #[arg(long, default_value_t = 1)]
    threads: usize,
    #[arg(long, default_value_t = 8 * 1024 * 1024)]
    max_body_bytes: usize,
    /// Maximum native retained recipe state per request (not process RSS).
    #[arg(long, default_value_t=256*1024*1024)]
    max_state_bytes: usize,
    /// Opt-in microbatch size, only for recipes declaring batchable: true.
    #[arg(long, default_value_t=1)]
    batch_size: usize,
    #[arg(long, default_value_t=3)]
    batch_wait_ms: u64,
    /// Experimental continuous decoder batching for explicitly opted-in CPU recipes.
    #[arg(long, default_value_t=1)]
    continuous_batch_size: usize,
    #[arg(long, default_value_t=256*1024*1024)]
    continuous_state_bytes: usize,
    /// After SIGTERM/SIGINT, keep serving (while readiness reports 503) for this
    /// long so the orchestrator can stop routing, then drain in-flight requests.
    #[arg(long, default_value_t = 0)]
    shutdown_delay_ms: u64,
    /// Write one JSON line per request to stderr. Failures are always logged.
    #[arg(long)]
    access_log: bool,
}

enum Worker { Legacy(PipelineRunner), Recipe(RecipeRunner) }
enum Definition { Legacy { app: IpxmlApp, labels: HashMap<String, Vec<String>> }, Recipe(Recipe) }

struct Deployment {
    definition: Definition,
    signatures: Value,
    pool: Mutex<Vec<Worker>>,
    permits: Arc<Semaphore>,
    workers: usize,
    api_key: String,
    started: Instant,
    batch: Mutex<Option<tokio::sync::mpsc::Sender<BatchJob>>>,
    batch_bytes: Arc<Semaphore>,
    continuous: bool,
    artifact_fingerprint: Option<String>,
    draining: AtomicBool,
    access_log: bool,
    metrics: metrics::Metrics,
}

impl Deployment {
    /// A closed permit semaphore means a worker panicked or the pool was lost:
    /// the process cannot recover and must be restarted by its supervisor.
    fn failed(&self) -> bool { self.permits.is_closed() }
}

/// Correlates a response, its `x-request-id` header and server-side log lines.
#[derive(Clone)]
struct RequestId(Arc<str>);

/// Reuse a caller-supplied id from a gateway when it is short and safe to log,
/// otherwise mint a random one.
fn request_id(headers: &HeaderMap) -> RequestId {
    let supplied = headers.get("x-request-id").and_then(|v| v.to_str().ok())
        .filter(|v| (1..=128).contains(&v.len()) && v.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b)));
    RequestId(match supplied {
        Some(id) => id.into(),
        None => format!("{:032x}", rand::random::<u128>()).into(),
    })
}

/// Structured stderr logging: one JSON object per line.
fn log(level: &str, event: &str, fields: Value) {
    let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or_default();
    let mut line = json!({"ts": ts, "level": level, "event": event});
    if let (Some(line), Value::Object(fields)) = (line.as_object_mut(), fields) { line.extend(fields); }
    eprintln!("{line}");
}

fn log_failure(id: &RequestId, status: StatusCode, err: &anyhow::Error) {
    let level = if status.is_server_error() { "error" } else { "warn" };
    log(level, "prediction_failed", json!({"request_id": &*id.0, "status": status.as_u16(), "error": format!("{err:#}")}));
}

fn error(status: StatusCode, code: &str, message: &str) -> Response {
    (status, Json(json!({"error": {"code": code, "message": message}}))).into_response()
}

fn authorized(headers: &HeaderMap, key: &str) -> bool {
    let Some(provided) = headers.get("authorization").and_then(|h| h.to_str().ok()).and_then(|s| s.strip_prefix("Bearer ")) else { return false };
    if provided.len() != key.len() { return false; }
    provided.bytes().zip(key.bytes()).fold(0u8, |acc, (a,b)| acc | (a ^ b)) == 0
}

// Liveness fails once the worker pool is unrecoverable so the orchestrator
// restarts the process instead of leaving a permanently unready replica.
async fn live(State(state): State<Arc<Deployment>>) -> Response {
    if state.failed() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "worker_pool_failed", "Deployment requires restart");
    }
    Json(json!({"status":"alive"})).into_response()
}

async fn ready(State(state): State<Arc<Deployment>>) -> Response {
    if state.failed() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "not_ready", "Deployment requires restart");
    }
    if state.draining.load(Ordering::Relaxed) {
        return error(StatusCode::SERVICE_UNAVAILABLE, "draining", "Deployment is shutting down");
    }
    Json(json!({"status":"ready"})).into_response()
}

async fn metrics_text(State(state): State<Arc<Deployment>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.api_key) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized", "Valid deployment bearer token required");
    }
    let draining = state.draining.load(Ordering::Relaxed);
    let body = state.metrics.render(&metrics::Gauges {
        workers: state.workers,
        available_workers: if state.failed() { 0 } else { state.permits.available_permits() },
        ready: !state.failed() && !draining,
        draining,
        uptime_seconds: state.started.elapsed().as_secs_f64(),
    });
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], body).into_response()
}

/// Assigns request ids, records metrics and writes the optional access log.
async fn observe(State(state): State<Arc<Deployment>>, mut req: Request, next: Next) -> Response {
    let id = request_id(req.headers());
    let route = metrics::route_label(req.uri().path());
    let method = req.method().clone();
    req.extensions_mut().insert(id.clone());
    let _in_flight = metrics::InFlight::new(&state.metrics);
    let started = Instant::now();
    let mut response = next.run(req).await;
    let elapsed = started.elapsed();
    let status = response.status();
    state.metrics.observe(route, status.as_u16(), elapsed);
    if state.access_log {
        log("info", "request", json!({"request_id": &*id.0, "method": method.as_str(), "route": route, "status": status.as_u16(), "ms": elapsed.as_secs_f64() * 1000.0}));
    }
    if let Ok(value) = HeaderValue::from_str(&id.0) { response.headers_mut().insert("x-request-id", value); }
    response
}

async fn metadata(State(state): State<Arc<Deployment>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.api_key) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized", "Valid deployment bearer token required");
    }
    let mut metadata = match &state.definition {
        Definition::Legacy { app, .. } => json!({"name":app.name,"version":app.version,"inputs":app.inputs,"outputs":app.outputs}),
        Definition::Recipe(recipe) => json!({"name":recipe.name,"recipe_version":recipe.recipe_version,"advanced":recipe.advanced,"inputs":recipe.inputs,"outputs":recipe.outputs}),
    };
    metadata["api_version"] = json!("1");
    metadata["continuous_batching"] = json!(state.continuous);
    metadata["artifact_fingerprint"] = json!(state.artifact_fingerprint);
    metadata["models"] = state.signatures.clone();
    metadata["workers"] = json!(state.workers);
    metadata["available_workers"] = json!(state.permits.available_permits());
    metadata["uptime_seconds"] = json!(state.started.elapsed().as_secs());
    Json(metadata).into_response()
}

/// A failed batch job's HTTP status, plus a client-safe message for 400s.
type JobError=(StatusCode,Option<String>);
struct BatchJob { input:Value, reply:tokio::sync::oneshot::Sender<Result<Value,JobError>>, request_id:RequestId, _bytes:tokio::sync::OwnedSemaphorePermit }
impl BatchJob {
    fn fail(self,status:StatusCode,err:&anyhow::Error){
        log_failure(&self.request_id,status,err);
        let message=(status==StatusCode::BAD_REQUEST).then(||format!("{err:#}"));
        let _=self.reply.send(Err((status,message)));
    }
}
// Each formed batch runs on its own warm worker, so `--workers N` with
// batching executes up to N batches concurrently instead of one at a time.
// The next batch keeps filling while every worker is busy.
async fn batch_loop(state:Arc<Deployment>,mut rx:tokio::sync::mpsc::Receiver<BatchJob>,size:usize,wait_ms:u64) {
    while let Some(first)=rx.recv().await {
        let permit=match state.permits.clone().acquire_owned().await{
            Ok(p)=>p,
            Err(_)=>{first.fail(StatusCode::SERVICE_UNAVAILABLE,&anyhow::anyhow!("Worker pool failed"));continue;}
        };
        let mut jobs=vec![first];
        let deadline=tokio::time::Instant::now()+std::time::Duration::from_millis(wait_ms);
        while jobs.len()<size {
            match tokio::time::timeout_at(deadline,rx.recv()).await {
                Ok(Some(job))=>jobs.push(job),
                _=>break,
            }
        }
        jobs.retain(|j|!j.reply.is_closed());
        if jobs.is_empty(){continue;}
        let recovery=state.clone();let worker_state=state.clone();
        let ids=jobs.iter().map(|j|j.request_id.0.to_string()).collect::<Vec<_>>();
        let job=tokio::task::spawn_blocking(move||{
            let _permit=permit;
            let Definition::Recipe(recipe)=&worker_state.definition else {return};
            // Validate each example separately so malformed requests do not poison
            // the entire group; full dtype validation is still performed by runner.
            let mut valid=Vec::new();
            for job in jobs {
                match ipxml_engine::batch::merge(recipe,std::slice::from_ref(&job.input)){
                    Err(err)=>job.fail(StatusCode::BAD_REQUEST,&err),
                    Ok(_)=>valid.push(job),
                }
            }
            if valid.is_empty(){return;}
            let inputs=valid.iter().map(|j|j.input.clone()).collect::<Vec<_>>();
            let mut worker=match worker_state.pool.lock(){
                Ok(mut p)=>match p.pop(){Some(w)=>w,None=>{worker_state.permits.close();return;}},
                Err(_)=>{worker_state.permits.close();return;}
            };
            let out=match &mut worker{
                Worker::Recipe(runner)=>ipxml_engine::batch::merge(recipe,&inputs).and_then(|v|runner.predict(&v,0)).and_then(|v|ipxml_engine::batch::split(v,valid.len())),
                _=>Err(anyhow::anyhow!("Invalid batch worker"))
            };
            if let Ok(mut pool)=worker_state.pool.lock(){pool.push(worker)}else{worker_state.permits.close();}
            match out{
                Ok(rows)=>{for (job,row) in valid.into_iter().zip(rows){let _=job.reply.send(Ok(row));}}
                Err(err)=>{for job in valid{job.fail(StatusCode::UNPROCESSABLE_ENTITY,&err);}}
            }
        });
        tokio::spawn(async move{
            if job.await.is_err(){
                log("error","worker_panicked",json!({"mode":"batch","request_ids":ids}));
                recovery.permits.close();
            }
        });
    }
}

// Admit new requests between decode iterations. Round-robin compatible groups
// share a graph invocation; completed/cancelled sequences immediately leave.
fn continuous_loop(mut decoder:ipxml_engine::recipe::continuous::Decoder,
    mut rx:tokio::sync::mpsc::Receiver<BatchJob>,size:usize,wait_ms:u64,limit:usize){
    use ipxml_engine::recipe::continuous::Sequence;
    struct Active{seq:Sequence,job:BatchJob}
    let mut active=Vec::<Active>::new();
    let capacity=size*2;
    let admit=|job:BatchJob,active:&mut Vec<Active>,decoder:&ipxml_engine::recipe::continuous::Decoder|{
        if job.reply.is_closed(){return Ok::<(),anyhow::Error>(());}
        match decoder.start(&job.input,rand::random()){
            Ok(seq)=>{
                let total=active.iter().try_fold(seq.bytes()?,|a,s|a.checked_add(s.seq.bytes()?).context("Active cache overflow"));
                if total.is_ok_and(|bytes|bytes<=limit){active.push(Active{seq,job});}
                else{job.fail(StatusCode::SERVICE_UNAVAILABLE,&anyhow::anyhow!("Continuous cache budget full"));}
            }
            Err(err)=>job.fail(StatusCode::BAD_REQUEST,&err),
        }
        Ok::<(),anyhow::Error>(())
    };
    loop{
        // Remove dead requests before admitting new ones.
        let mut retained=Vec::new();
        for a in active.drain(..){
            if a.job.reply.is_closed(){continue;}
            if a.seq.expired(){a.job.fail(StatusCode::GATEWAY_TIMEOUT,&anyhow::anyhow!("Sequence deadline exceeded"));}
            else{retained.push(a);}
        }
        active=retained;
        if active.is_empty(){
            let Some(job)=rx.blocking_recv()else{break;};
            let _=admit(job,&mut active,&decoder);
            if wait_ms>0{std::thread::sleep(std::time::Duration::from_millis(wait_ms));}
        }
        while active.len()<capacity{
            match rx.try_recv(){Ok(job)=>{let _=admit(job,&mut active,&decoder);},Err(_)=>break}
        }
        if active.is_empty(){continue;}
        let key=active[0].seq.signature();
        let mut group=Vec::new();let mut rest=Vec::new();
        for a in active.drain(..){
            if group.len()<size&&a.seq.signature()==key{group.push(a);}else{rest.push(a);}
        }
        active=rest;
        let result=decoder.step(&mut group.iter_mut().map(|a|&mut a.seq).collect::<Vec<_>>());
        if let Err(err)=result{
            for a in group{a.job.fail(StatusCode::UNPROCESSABLE_ENTITY,&err);}
            continue;
        }
        let bytes=active.iter().chain(group.iter()).try_fold(0usize,|a,s|a.checked_add(s.seq.bytes()?).context("Active cache overflow"));
        if !bytes.is_ok_and(|b|b<=limit){
            for a in group{a.job.fail(StatusCode::SERVICE_UNAVAILABLE,&anyhow::anyhow!("Continuous cache budget exceeded"));}
            continue;
        }
        for a in group{
            if a.job.reply.is_closed(){continue;}
            if a.seq.finished(){
                match decoder.finish(a.seq){
                    Ok(value)=>{let _=a.job.reply.send(Ok(value));}
                    Err(err)=>a.job.fail(StatusCode::INTERNAL_SERVER_ERROR,&err),
                }
            }else{active.push(a);}
        }
    }
}

struct RequestGuard(Arc<AtomicBool>);
impl Drop for RequestGuard{fn drop(&mut self){self.0.store(true,Ordering::Relaxed);}}
struct WorkerGuard { state:Arc<Deployment>, returned:bool }
impl Drop for WorkerGuard{fn drop(&mut self){if !self.returned{self.state.permits.close();}}}
async fn predict(State(state): State<Arc<Deployment>>, Extension(request_id): Extension<RequestId>, headers: HeaderMap, body: axum::body::Bytes) -> Response {
    if !authorized(&headers, &state.api_key) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized", "Valid deployment bearer token required");
    }
    let request_start = Instant::now();
    let batch=state.batch.lock().ok().and_then(|b|b.clone());
    if let Some(batch)=batch {
        let Ok(bytes)=state.batch_bytes.clone().try_acquire_many_owned(body.len().max(1) as u32) else {return error(StatusCode::SERVICE_UNAVAILABLE,"capacity_exhausted","Batch byte budget full");};
        let input=match serde_json::from_slice::<Value>(&body){Ok(v)=>v,Err(e)=>{
            log_failure(&request_id,StatusCode::BAD_REQUEST,&e.into());
            return error(StatusCode::BAD_REQUEST,"invalid_input","Expected JSON");
        }};
        let (reply,rx)=tokio::sync::oneshot::channel();
        if batch.try_send(BatchJob{input,reply,request_id:request_id.clone(),_bytes:bytes}).is_err(){return error(StatusCode::SERVICE_UNAVAILABLE,"capacity_exhausted","Batch queue full");}
        return match rx.await {
            Ok(Ok(mut value))=>{value["timing"]["request_ms"]=json!(request_start.elapsed().as_secs_f64()*1000.0);Json(value).into_response()},
            Ok(Err((code,Some(message))))=>error(code,"invalid_input",&message),
            Ok(Err((code,None)))=>error(code,"prediction_failed","Batch prediction failed"),
            Err(_)=>error(StatusCode::SERVICE_UNAVAILABLE,"not_ready","Batch worker unavailable"),
        };
    }
    let permit = match state.permits.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            let mut response = error(StatusCode::SERVICE_UNAVAILABLE, "capacity_exhausted", "No warm worker is available; retry via the deployment gateway");
            response.headers_mut().insert("retry-after", axum::http::HeaderValue::from_static("1"));
            return response;
        }
    };

    let recovery = state.clone();
    let panic_id = request_id.clone();
    let cancelled=Arc::new(AtomicBool::new(false));
    let _request_guard=RequestGuard(cancelled.clone());
    let result = tokio::task::spawn_blocking(move || -> Response {
        let _permit = permit;
        let raw = match std::str::from_utf8(&body) {
            Ok(raw) => raw,
            Err(e) => return { log_failure(&request_id, StatusCode::BAD_REQUEST, &e.into()); error(StatusCode::BAD_REQUEST, "invalid_input", "Request must be UTF-8 JSON") },
        };
        let mut runner = match state.pool.lock() {
            Ok(mut pool) => match pool.pop() {
                Some(runner) => runner,
                None => return error(StatusCode::SERVICE_UNAVAILABLE, "not_ready", "No healthy worker"),
            },
            Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE, "not_ready", "Worker pool unavailable"),
        };

        let mut guard=WorkerGuard{state:state.clone(),returned:false};
        let result = match (&mut runner, &state.definition) {
            (Worker::Legacy(runner), Definition::Legacy { app, labels }) => {
                match parse_inputs(app, raw) {
                    Ok(inputs) => match runner.run_profiled(app, &inputs, labels) {
                        Ok(report) => json_outputs(report.outputs).map(|outputs| json!({"outputs": outputs, "timing": {
                            "total_ms":report.total_ms,"postprocess_ms":report.postprocess_ms,"stages":report.stages
                        }})).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e)),
                        Err(e) => Err((StatusCode::UNPROCESSABLE_ENTITY, e)),
                    },
                    Err(e) => Err((StatusCode::BAD_REQUEST, e)),
                }
            }
            (Worker::Recipe(runner), Definition::Recipe(_)) => match serde_json::from_str::<Value>(raw) {
                Ok(input) => runner.predict_with_events(&input, rand::random(),cancelled,&mut |_,_|Ok(())).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e)),
                Err(e) => Err((StatusCode::BAD_REQUEST, e.into())),
            },
            _ => Err((StatusCode::INTERNAL_SERVER_ERROR, anyhow::anyhow!("Worker and definition types differ"))),
        };
        if let Ok(mut pool) = state.pool.lock() { pool.push(runner);guard.returned=true; } else { state.permits.close(); }
        match result {
            Ok(mut value) => {
                value["timing"]["request_ms"] = json!(request_start.elapsed().as_secs_f64()*1000.0);
                Json(value).into_response()
            }
            Err((code, err)) => {
                log_failure(&request_id, code, &err);
                // Request-shape errors are safe and useful to return to the caller;
                // inference errors can name graph internals and stay server-side.
                if code == StatusCode::BAD_REQUEST {
                    error(code, "invalid_input", &format!("{err:#}"))
                } else {
                    error(code, "prediction_failed", "Input validation or inference failed")
                }
            }
        }
    }).await;

    match result {
        Ok(response) => response,
        Err(_) => {
            log("error", "worker_panicked", json!({"mode": "predict", "request_id": &*panic_id.0}));
            recovery.permits.close();
            error(StatusCode::INTERNAL_SERVER_ERROR, "worker_failed", "Worker failed")
        }
    }
}

// Dropping the HTTP response cancels request-local graph execution.
// The receiver lives as long as the SSE body, so it also tracks active streams
// (the request middleware only sees the time until response headers).
struct StreamReceiver {
    rx: tokio::sync::mpsc::Receiver<Event>,
    cancelled: Arc<AtomicBool>,
    state: Arc<Deployment>,
}
impl Drop for StreamReceiver {
    fn drop(&mut self) {
        self.cancelled.store(true,Ordering::Relaxed);
        self.state.metrics.active_streams.fetch_sub(1,Ordering::Relaxed);
    }
}

async fn stream_recipe(State(state): State<Arc<Deployment>>, Extension(request_id): Extension<RequestId>, headers: HeaderMap, body: axum::body::Bytes) -> Response {
    if !authorized(&headers,&state.api_key) { return error(StatusCode::UNAUTHORIZED,"unauthorized","Valid deployment bearer token required"); }
    if state.continuous {return error(StatusCode::BAD_REQUEST,"unsupported","Continuous decoder mode returns final outputs only");}
    if !matches!(&state.definition,Definition::Recipe(_)) { return error(StatusCode::BAD_REQUEST,"unsupported","Streaming requires a typed recipe"); }
    let input: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            log_failure(&request_id, StatusCode::BAD_REQUEST, &e.into());
            return error(StatusCode::BAD_REQUEST,"invalid_input","Expected UTF-8 JSON");
        }
    };
    let permit = match state.permits.clone().try_acquire_owned() {
        Ok(v) => v,
        Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE,"capacity_exhausted","No warm worker available"),
    };
    let (tx,rx) = tokio::sync::mpsc::channel::<Event>(32);
    let cancelled = Arc::new(AtomicBool::new(false));
    state.metrics.active_streams.fetch_add(1,Ordering::Relaxed);
    let receiver = StreamReceiver { rx, cancelled:cancelled.clone(), state:state.clone() };
    let recovery = state.clone();
    let panic_id = request_id.clone();
    // Supervise the blocking job so a panicked worker cannot silently consume capacity.
    let job = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut worker = match state.pool.lock() {
            Ok(mut pool) => match pool.pop() { Some(w) => w, None => { state.permits.close(); return; } },
            Err(_) => { state.permits.close(); return; }
        };
        let result = match &mut worker {
            Worker::Recipe(runner) => runner.predict_with_events(&input,rand::random(),cancelled.clone(),&mut |name,value| {
                let data = serde_json::to_string(&json!({"name":name,"value":value}))?;
                anyhow::ensure!(data.len() <= 256*1024,"Event too large");
                // Slow clients do not stall or accumulate unbounded events.
                tx.try_send(Event::default().event("output").data(data)).map_err(|_| anyhow::anyhow!("Stream backpressure or disconnect"))
            }),
            _ => Err(anyhow::anyhow!("Invalid worker type")),
        };
        if let Ok(mut pool) = state.pool.lock() { pool.push(worker); } else { state.permits.close(); }
        let event = match result {
            Ok(value) => Event::default().event("done").data(value.to_string()),
            Err(err) => {
                // A client disconnect is expected; anything else is a real failure.
                if cancelled.load(Ordering::Relaxed) || tx.is_closed() {
                    log("info", "stream_cancelled", json!({"request_id": &*request_id.0}));
                } else {
                    log_failure(&request_id, StatusCode::UNPROCESSABLE_ENTITY, &err);
                }
                Event::default().event("error").data("{\"error\":\"prediction_failed\"}")
            }
        };
        // Terminal delivery is bounded as well; EOF without done is an incomplete stream.
        let _ = tx.try_send(event);
    });
    tokio::spawn(async move {
        if job.await.is_err() {
            log("error", "worker_panicked", json!({"mode": "stream", "request_id": &*panic_id.0}));
            recovery.permits.close();
        }
    });
    let stream = futures_util::stream::unfold(receiver,|mut receiver| async move {
        receiver.rx.recv().await.map(|event| (Ok::<_,Infallible>(event),receiver))
    });
    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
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
    if args.shutdown_delay_ms > 120_000 {
        bail!("shutdown-delay-ms must be 0..=120000");
    }
    let api_key = std::env::var("IPXML_API_KEY").context("Set IPXML_API_KEY to a deployment-specific bearer secret")?;
    if api_key.len() < 32 || !api_key.bytes().all(|b| b.is_ascii_graphic()) {
        bail!("IPXML_API_KEY must contain at least 32 printable non-space ASCII characters");
    }
    let started = Instant::now();
    let artifact_fingerprint=if let Some(path)=&args.artifact_lock{
        let recipe=args.recipe.as_ref().context("Artifact lock requires recipe")?;
        let root=args.artifact_root.as_deref().unwrap_or_else(||recipe.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(std::path::Path::new(".")));
        let lock=ipxml_engine::artifacts::ArtifactLock::read(path)?;
        lock.verify(recipe,root)?;
        Some(lock.fingerprint()?)
    }else{None};
    let (definition, signatures, pool) = if let Some(recipe_path) = &args.recipe {
        let recipe = read_recipe(recipe_path)?;
        let root = args.artifact_root.as_deref().unwrap_or_else(|| recipe_path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new(".")));
        let first = RecipeRunner::new_with_ceiling(recipe.clone(), root, args.threads,args.max_state_bytes)?;
        let signatures = first.signatures();
        let mut pool = vec![Worker::Recipe(first)];
        for _ in 1..args.workers { pool.push(Worker::Recipe(RecipeRunner::new_with_ceiling(recipe.clone(), root, args.threads,args.max_state_bytes)?)); }
        (Definition::Recipe(recipe), signatures, pool)
    } else {
        let mut definition = match (&args.bundle, &args.manifest) {
            (Some(bundle), None) => load_bundle(bundle)?,
            (None, Some(manifest)) => load_project(manifest, args.artifact_root.as_deref())?,
            _ => bail!("Specify one bundle, manifest or recipe"),
        };
        let first = PipelineRunner::from_entries(&definition.models, Some(args.threads))?;
        first.complete_manifest(&mut definition.app)?;
        let signatures = first.signatures();
        let mut pool = vec![Worker::Legacy(first)];
        for _ in 1..args.workers { pool.push(Worker::Legacy(PipelineRunner::from_entries(&definition.models, Some(args.threads))?)); }
        (Definition::Legacy { app: definition.app, labels: definition.labels }, signatures, pool)
    };
    if !(1..=32).contains(&args.batch_size) || args.batch_wait_ms>50 {bail!("Batch size 1..=32, wait 0..=50ms");}
    if args.batch_size>1 && !matches!(&definition,Definition::Recipe(recipe) if recipe.batchable) {bail!("Batching requires batchable recipe");}
    if !(1..=16).contains(&args.continuous_batch_size) || !(1..=2*1024*1024*1024usize).contains(&args.continuous_state_bytes){bail!("Invalid continuous limits");}
    if args.continuous_batch_size>1 && (args.batch_size>1 || args.workers!=1 || !matches!(&definition,Definition::Recipe(r) if r.continuous_batchable)){bail!("Continuous mode requires one worker, batch-size 1, and continuous_batchable recipe");}
    let mut pool=pool;
    let decoder=if args.continuous_batch_size>1 {
        let Some(Worker::Recipe(runner))=pool.pop() else{bail!("Missing recipe worker")};
        Some(ipxml_engine::recipe::continuous::Decoder::new(runner)?)
    }else{None};
    let state = Arc::new(Deployment {
        definition,
        signatures,
        pool: Mutex::new(pool),
        permits: Arc::new(Semaphore::new(args.workers)),
        workers: args.workers,
        api_key,
        started,
        batch:Mutex::new(None),
        batch_bytes:Arc::new(Semaphore::new(64*1024*1024)),
        continuous:decoder.is_some(),
        artifact_fingerprint,
        draining:AtomicBool::new(false),
        access_log:args.access_log,
        metrics:metrics::Metrics::default(),
    });
    if let Some(decoder)=decoder{
        let (tx,rx)=tokio::sync::mpsc::channel(args.continuous_batch_size*2);
        *state.batch.lock().map_err(|_|anyhow::anyhow!("Continuous init failed"))?=Some(tx);
        let state2=state.clone();let size=args.continuous_batch_size;let wait=args.batch_wait_ms;let limit=args.continuous_state_bytes;
        let job=tokio::task::spawn_blocking(move||continuous_loop(decoder,rx,size,wait,limit));
        tokio::spawn(async move{
            if job.await.is_err(){log("error","worker_panicked",json!({"mode":"continuous"}));}
            state2.permits.close();
        });
    }else if args.batch_size>1 {
        let (tx,rx)=tokio::sync::mpsc::channel(args.batch_size*2);
        *state.batch.lock().map_err(|_|anyhow::anyhow!("Batch init failed"))?=Some(tx);
        tokio::spawn(batch_loop(state.clone(),rx,args.batch_size,args.batch_wait_ms));
    }
    let router = Router::new()
        .route("/health/live", get(live))
        .route("/health/ready", get(ready))
        .route("/metrics", get(metrics_text))
        .route("/v1/metadata", get(metadata))
        .route("/v1/predict", post(predict))
        .route("/v1/stream", post(stream_recipe))
        .layer(DefaultBodyLimit::max(args.max_body_bytes))
        .layer(middleware::from_fn_with_state(state.clone(), observe))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind(args.bind).await?;
    let addr = listener.local_addr()?;
    log("info", "ready", json!({"bind": addr.to_string(), "workers": args.workers, "threads": args.threads, "startup_ms": started.elapsed().as_secs_f64() * 1000.0}));
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal(state.clone(), Duration::from_millis(args.shutdown_delay_ms)))
        .await?;
    // Closing the batch queue lets the batching and continuous loops finish
    // their current work and exit, so the runtime can shut down.
    if let Ok(mut batch) = state.batch.lock() { batch.take(); }
    log("info", "stopped", json!({"uptime_seconds": state.started.elapsed().as_secs_f64()}));
    Ok(())
}

/// Resolves when SIGTERM or SIGINT arrives. Readiness flips to 503 at once;
/// the listener keeps serving for `delay` so endpoint removal can propagate,
/// then axum stops accepting and waits for in-flight requests to finish.
async fn shutdown_signal(state: Arc<Deployment>, delay: Duration) {
    let interrupt = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            log("warn", "signal_handler_unavailable", json!({"signal": "SIGINT", "error": err.to_string()}));
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => { signal.recv().await; }
            Err(err) => {
                log("warn", "signal_handler_unavailable", json!({"signal": "SIGTERM", "error": err.to_string()}));
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! { _ = interrupt => {}, _ = terminate => {} }
    state.draining.store(true, Ordering::Relaxed);
    log("info", "draining", json!({"delay_ms": delay.as_millis() as u64, "in_flight": state.metrics.in_flight.load(Ordering::Relaxed)}));
    tokio::time::sleep(delay).await;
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

    #[test]
    fn request_ids_are_propagated_only_when_safe() {
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "gw-123_abc.def:9".parse().unwrap());
        assert_eq!(&*request_id(&headers).0, "gw-123_abc.def:9");
        headers.insert("x-request-id", "has space\"quote".parse().unwrap());
        let minted = request_id(&headers);
        assert_eq!(minted.0.len(), 32);
        assert!(minted.0.bytes().all(|b| b.is_ascii_hexdigit()));
        headers.insert("x-request-id", "a".repeat(129).parse().unwrap());
        assert_eq!(request_id(&headers).0.len(), 32);
        assert_ne!(request_id(&HeaderMap::new()).0, request_id(&HeaderMap::new()).0);
    }
}
