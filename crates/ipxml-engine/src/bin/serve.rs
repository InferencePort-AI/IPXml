//! One deployment per process; the platform owns routing and replica lifecycle.
use std::{collections::HashMap, net::SocketAddr, path::PathBuf, sync::{Arc, Mutex}, time::Instant};
use anyhow::{Context, Result, bail};
use axum::{Router, extract::{DefaultBodyLimit, State}, http::{HeaderMap, StatusCode}, response::{IntoResponse, Response}, routing::{get, post}, Json};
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

struct BatchJob { input:Value, reply:tokio::sync::oneshot::Sender<Result<Value,StatusCode>>, _bytes:tokio::sync::OwnedSemaphorePermit }
async fn batch_loop(state:Arc<Deployment>,mut rx:tokio::sync::mpsc::Receiver<BatchJob>,size:usize,wait_ms:u64) {
    while let Some(first)=rx.recv().await {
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
        let permit=match state.permits.clone().try_acquire_owned(){
            Ok(p)=>p,
            Err(_)=>{for job in jobs{let _=job.reply.send(Err(StatusCode::SERVICE_UNAVAILABLE));}continue;}
        };
        let recovery=state.clone();let worker_state=state.clone();
        let result=tokio::task::spawn_blocking(move||{
            let _permit=permit;
            let Definition::Recipe(recipe)=&worker_state.definition else {return};
            // Validate each example separately so malformed requests do not poison
            // the entire group; full dtype validation is still performed by runner.
            let mut valid=Vec::new();
            for job in jobs {
                if ipxml_engine::batch::merge(recipe,std::slice::from_ref(&job.input)).is_err(){
                    let _=job.reply.send(Err(StatusCode::BAD_REQUEST));
                }else{valid.push(job);}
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
                Err(_)=>{for job in valid{let _=job.reply.send(Err(StatusCode::UNPROCESSABLE_ENTITY));}}
            }
        }).await;
        if result.is_err(){recovery.permits.close();}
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
                else{let _=job.reply.send(Err(StatusCode::SERVICE_UNAVAILABLE));}
            }
            Err(_)=>{let _=job.reply.send(Err(StatusCode::BAD_REQUEST));}
        }
        Ok::<(),anyhow::Error>(())
    };
    loop{
        // Remove dead requests before admitting new ones.
        let mut retained=Vec::new();
        for a in active.drain(..){
            if a.job.reply.is_closed(){continue;}
            if a.seq.expired(){let _=a.job.reply.send(Err(StatusCode::GATEWAY_TIMEOUT));}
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
        if result.is_err(){
            for a in group{let _=a.job.reply.send(Err(StatusCode::UNPROCESSABLE_ENTITY));}
            continue;
        }
        let bytes=active.iter().chain(group.iter()).try_fold(0usize,|a,s|a.checked_add(s.seq.bytes()?).context("Active cache overflow"));
        if !bytes.is_ok_and(|b|b<=limit){
            for a in group{let _=a.job.reply.send(Err(StatusCode::SERVICE_UNAVAILABLE));}
            continue;
        }
        for a in group{
            if a.job.reply.is_closed(){continue;}
            if a.seq.finished(){
                let _=a.job.reply.send(decoder.finish(a.seq).map_err(|_|StatusCode::INTERNAL_SERVER_ERROR));
            }else{active.push(a);}
        }
    }
}

struct RequestGuard(Arc<AtomicBool>);
impl Drop for RequestGuard{fn drop(&mut self){self.0.store(true,Ordering::Relaxed);}}
struct WorkerGuard { state:Arc<Deployment>, returned:bool }
impl Drop for WorkerGuard{fn drop(&mut self){if !self.returned{self.state.permits.close();}}}
async fn predict(State(state): State<Arc<Deployment>>, headers: HeaderMap, body: axum::body::Bytes) -> Response {
    if !authorized(&headers, &state.api_key) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized", "Valid deployment bearer token required");
    }
    let request_start = Instant::now();
    let batch=state.batch.lock().ok().and_then(|b|b.clone());
    if let Some(batch)=batch {
        let Ok(bytes)=state.batch_bytes.clone().try_acquire_many_owned(body.len().max(1) as u32) else {return error(StatusCode::SERVICE_UNAVAILABLE,"capacity_exhausted","Batch byte budget full");};
        let input=match serde_json::from_slice::<Value>(&body){Ok(v)=>v,Err(_)=>return error(StatusCode::BAD_REQUEST,"invalid_input","Expected JSON")};
        let (reply,rx)=tokio::sync::oneshot::channel();
        if batch.try_send(BatchJob{input,reply,_bytes:bytes}).is_err(){return error(StatusCode::SERVICE_UNAVAILABLE,"capacity_exhausted","Batch queue full");}
        return match rx.await {
            Ok(Ok(mut value))=>{value["timing"]["request_ms"]=json!(request_start.elapsed().as_secs_f64()*1000.0);Json(value).into_response()},
            Ok(Err(code))=>error(code,"prediction_failed","Batch prediction failed"),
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
    let cancelled=Arc::new(AtomicBool::new(false));
    let _request_guard=RequestGuard(cancelled.clone());
    let result = tokio::task::spawn_blocking(move || -> Response {
        let _permit = permit;
        let raw = match std::str::from_utf8(&body) {
            Ok(raw) => raw,
            Err(_) => return error(StatusCode::BAD_REQUEST, "invalid_input", "Request must be UTF-8 JSON"),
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
                        }})).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR),
                        Err(_) => Err(StatusCode::UNPROCESSABLE_ENTITY),
                    },
                    Err(_) => Err(StatusCode::BAD_REQUEST),
                }
            }
            (Worker::Recipe(runner), Definition::Recipe(_)) => match serde_json::from_str::<Value>(raw) {
                Ok(input) => runner.predict_with_events(&input, rand::random(),cancelled,&mut |_,_|Ok(())).map_err(|_| StatusCode::UNPROCESSABLE_ENTITY),
                Err(_) => Err(StatusCode::BAD_REQUEST),
            },
            _ => Err(StatusCode::INTERNAL_SERVER_ERROR),
        };
        if let Ok(mut pool) = state.pool.lock() { pool.push(runner);guard.returned=true; } else { state.permits.close(); }
        match result {
            Ok(mut value) => {
                value["timing"]["request_ms"] = json!(request_start.elapsed().as_secs_f64()*1000.0);
                Json(value).into_response()
            }
            Err(code) => error(code, "prediction_failed", "Input validation or inference failed"),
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

// Dropping the HTTP response cancels request-local graph execution.
struct StreamReceiver {
    rx: tokio::sync::mpsc::Receiver<Event>,
    cancelled: Arc<AtomicBool>,
}
impl Drop for StreamReceiver {
    fn drop(&mut self) { self.cancelled.store(true,Ordering::Relaxed); }
}

async fn stream_recipe(State(state): State<Arc<Deployment>>, headers: HeaderMap, body: axum::body::Bytes) -> Response {
    if !authorized(&headers,&state.api_key) { return error(StatusCode::UNAUTHORIZED,"unauthorized","Valid deployment bearer token required"); }
    if state.continuous {return error(StatusCode::BAD_REQUEST,"unsupported","Continuous decoder mode returns final outputs only");}
    if !matches!(&state.definition,Definition::Recipe(_)) { return error(StatusCode::BAD_REQUEST,"unsupported","Streaming requires a typed recipe"); }
    let input: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST,"invalid_input","Expected UTF-8 JSON"),
    };
    let permit = match state.permits.clone().try_acquire_owned() {
        Ok(v) => v,
        Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE,"capacity_exhausted","No warm worker available"),
    };
    let (tx,rx) = tokio::sync::mpsc::channel::<Event>(32);
    let cancelled = Arc::new(AtomicBool::new(false));
    let receiver = StreamReceiver { rx, cancelled:cancelled.clone() };
    let recovery = state.clone();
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
            Err(_) => Event::default().event("error").data("{\"error\":\"prediction_failed\"}"),
        };
        // Terminal delivery is bounded as well; EOF without done is an incomplete stream.
        let _ = tx.try_send(event);
    });
    tokio::spawn(async move {
        if job.await.is_err() { recovery.permits.close(); }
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
        let mut first = PipelineRunner::from_entries(&definition.models, Some(args.threads))?;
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
    });
    if let Some(decoder)=decoder{
        let (tx,rx)=tokio::sync::mpsc::channel(args.continuous_batch_size*2);
        *state.batch.lock().map_err(|_|anyhow::anyhow!("Continuous init failed"))?=Some(tx);
        let state2=state.clone();let size=args.continuous_batch_size;let wait=args.batch_wait_ms;let limit=args.continuous_state_bytes;
        let job=tokio::task::spawn_blocking(move||continuous_loop(decoder,rx,size,wait,limit));
        tokio::spawn(async move{let _=job.await;state2.permits.close();});
    }else if args.batch_size>1 {
        let (tx,rx)=tokio::sync::mpsc::channel(args.batch_size*2);
        *state.batch.lock().map_err(|_|anyhow::anyhow!("Batch init failed"))?=Some(tx);
        tokio::spawn(batch_loop(state.clone(),rx,args.batch_size,args.batch_wait_ms));
    }
    let router = Router::new()
        .route("/health/live", get(live))
        .route("/health/ready", get(ready))
        .route("/v1/metadata", get(metadata))
        .route("/v1/predict", post(predict))
        .route("/v1/stream", post(stream_recipe))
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
