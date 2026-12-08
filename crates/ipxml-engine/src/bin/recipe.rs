use std::{path::PathBuf, fs::File, io::Read};
use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use ipxml_engine::recipe::{read_recipe, RecipeRunner};

#[derive(Parser)]
struct Args { #[command(subcommand)] command: Command }
#[derive(Subcommand)]
enum Command {
    Stage { #[arg(long)] recipe: PathBuf, #[arg(long)] artifact_root: PathBuf, #[arg(long, default_value_t=20*1024*1024*1024u64)] max_bytes: u64 },
    Check { #[arg(long)] recipe: PathBuf, #[arg(long)] artifact_root: PathBuf, #[arg(long,default_value_t=1)] threads: usize },
    Predict { #[arg(long)] recipe: PathBuf, #[arg(long)] artifact_root: PathBuf, #[arg(long)] input: PathBuf, #[arg(long,default_value_t=1)] threads: usize, #[arg(long,default_value_t=0)] seed: u64 },
}
fn main() -> Result<()> {
    match Args::parse().command {
        Command::Stage { recipe, artifact_root, max_bytes } => {
            ipxml_engine::artifacts::stage(&read_recipe(&recipe)?, &artifact_root,max_bytes)?;
            println!("Staged artifacts at {}",artifact_root.display());
        }
        Command::Check { recipe, artifact_root, threads } => {
            let r = RecipeRunner::new(read_recipe(&recipe)?,&artifact_root,threads)?;
            println!("Valid recipe: {}",r.recipe.name);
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
