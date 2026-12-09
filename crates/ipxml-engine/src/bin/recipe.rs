use std::{path::PathBuf, fs::File, io::Read};
use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use ipxml_engine::recipe::{read_recipe, RecipeRunner};

#[derive(Parser)]
struct Args { #[command(subcommand)] command: Command }
#[derive(Subcommand)]
enum Command {
    /// Hash declared model files and explicitly listed external data sidecars.
    Lock { #[arg(long)] recipe:PathBuf, #[arg(long)] artifact_root:PathBuf, #[arg(long)] output:PathBuf, #[arg(long="file")] files:Vec<String> },
    /// Check content against a trusted deployment lock.
    Verify { #[arg(long)] recipe:PathBuf, #[arg(long)] artifact_root:PathBuf, #[arg(long)] lock:PathBuf },
    /// Generate editable YAML from a trusted local ONNX graph.
    Scaffold { #[arg(long)] artifact_root:PathBuf, #[arg(long)] model:String, #[arg(long,default_value="model")] name:String,
        #[arg(long,default_value="raw",value_parser=["raw","embedding"])] profile:String,
        #[arg(long)] tokenizer:Option<String>, #[arg(long,default_value_t=256)] max_length:usize,
        #[arg(long)] output:PathBuf },
    Benchmark { #[arg(long)] recipe: PathBuf, #[arg(long)] artifact_root: PathBuf, #[arg(long)] input: PathBuf, #[arg(long,default_value_t=1)] threads: usize, #[arg(long,default_value_t=3)] warmup: usize, #[arg(long,default_value_t=30)] iterations: usize },
    Stage { #[arg(long)] recipe: PathBuf, #[arg(long)] artifact_root: PathBuf, #[arg(long, default_value_t=20*1024*1024*1024u64)] max_bytes: u64 },
    Check { #[arg(long)] recipe: PathBuf, #[arg(long)] artifact_root: PathBuf, #[arg(long,default_value_t=1)] threads: usize },
    Predict { #[arg(long)] recipe: PathBuf, #[arg(long)] artifact_root: PathBuf, #[arg(long)] input: PathBuf, #[arg(long,default_value_t=1)] threads: usize, #[arg(long,default_value_t=0)] seed: u64 },
}
fn main() -> Result<()> {
    match Args::parse().command {
        Command::Lock{recipe,artifact_root,output,files}=>{
            let lock=ipxml_engine::artifacts::ArtifactLock::create(&recipe,&artifact_root,&files)?;
            lock.write_new(&output)?;
            println!("{}",lock.fingerprint()?);
        }
        Command::Verify{recipe,artifact_root,lock}=>{
            let lock=ipxml_engine::artifacts::ArtifactLock::read(&lock)?;
            lock.verify(&recipe,&artifact_root)?;
            println!("{}",lock.fingerprint()?);
        }
        Command::Scaffold{artifact_root,model,name,profile,tokenizer,max_length,output}=>{
            use std::io::Write;
            let recipe=ipxml_engine::scaffold::scaffold(&artifact_root,&model,&name,&profile,tokenizer.as_deref(),max_length)?;
            let yaml=serde_yaml::to_string(&recipe)?;
            let mut f=File::options().create_new(true).write(true).open(&output)?;
            f.write_all(yaml.as_bytes())?;
            println!("Created {}",output.display());
        }
        Command::Benchmark { recipe, artifact_root, input, threads, warmup, iterations } => {
            ensure!(warmup<=100 && (1..=1000).contains(&iterations),"Invalid benchmark counts");
            let mut raw = String::new(); File::open(input)?.take(8*1024*1024+1).read_to_string(&mut raw)?;
            ensure!(raw.len()<=8*1024*1024,"Input exceeds limit");
            let raw=serde_json::from_str(&raw)?;
            let loading=std::time::Instant::now();
            let mut runner=RecipeRunner::new(read_recipe(&recipe)?,&artifact_root,threads)?;
            let load_ms=loading.elapsed().as_secs_f64()*1000.0;
            for i in 0..warmup { runner.predict(&raw,i as u64)?; }
            let mut times=Vec::new();
            for i in 0..iterations {
                let started=std::time::Instant::now();
                runner.predict(&raw,i as u64)?;
                times.push(started.elapsed().as_secs_f64()*1000.0);
            }
            times.sort_by(f64::total_cmp);
            let total=times.iter().sum::<f64>();
            let percentile=|p:f64| times[((p*times.len() as f64).ceil() as usize).saturating_sub(1).min(times.len()-1)];
            println!("{}",serde_json::to_string_pretty(&serde_json::json!({
                "recipe":runner.recipe.name,"load_ms":load_ms,"warmup":warmup,"iterations":iterations,"threads_ceiling":threads,
                "mean_ms":total/iterations as f64,"p50_ms":percentile(0.5),"p95_ms":percentile(0.95),"p99_ms":percentile(0.99),
                "serial_predictions_per_second":iterations as f64*1000.0/total,"scope":"warm single-worker local predictions; excludes HTTP"
            }))?);
        }
        Command::Stage { recipe, artifact_root, max_bytes } => {
            ipxml_engine::artifacts::stage(&read_recipe(&recipe)?, &artifact_root,max_bytes)?;
            println!("Staged artifacts at {}",artifact_root.display());
        }
        Command::Check { recipe, artifact_root, threads } => {
            let r = RecipeRunner::new(read_recipe(&recipe)?,&artifact_root,threads)?;
            println!("Valid recipe: {}",r.recipe.name);
            println!("{}",serde_json::to_string_pretty(&r.plan_summary())?);
        }
        Command::Predict { recipe, artifact_root, input, threads, seed } => {
            let mut raw = String::new(); File::open(input)?.take(8*1024*1024+1).read_to_string(&mut raw)?;
            ensure!(raw.len() <= 8*1024*1024,"Input exceeds limit");
            let mut r = RecipeRunner::new(read_recipe(&recipe)?,&artifact_root,threads)?;
            println!("{}",serde_json::to_string_pretty(&r.predict(&serde_json::from_str(&raw)?,seed)?)?);
        }
    }
    Ok(())
}
