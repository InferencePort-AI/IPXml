//! Host-side artifact staging. Not exposed to the prediction HTTP endpoint.
//! Run this in a separate restricted network/storage context.
use std::{fs::{self, File}, io::{Read, Write}, path::Path, time::Duration};
use anyhow::{Context, Result, ensure, bail};
use sha2::{Sha256, Digest};
use crate::recipe::Recipe;

pub fn verify_file(path: &Path, expected: &str) -> Result<()> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64*1024];
    loop { let n = file.read(&mut buf)?; if n==0 { break; } hasher.update(&buf[..n]); }
    ensure!(format!("{:x}",hasher.finalize()).eq_ignore_ascii_case(expected),"Artifact digest mismatch");
    Ok(())
}

// Conservative URL path alphabet: no query, escape, traversal or URL delimiters.
fn valid_file(path: &str) -> bool {
    ipxml_schema::validate_relative_path(path).is_ok() && path.bytes().all(|b| b.is_ascii_alphanumeric() || b"/._-".contains(&b))
}

pub fn stage(recipe: &Recipe, destination: &Path, max_bytes: u64) -> Result<()> {
    recipe.validate()?;
    let repo = recipe.repository.as_ref().context("Recipe has no repository metadata")?;
    ensure!(max_bytes > 0 && max_bytes <= 1024*1024*1024*1024,"Invalid artifact byte ceiling");
    ensure!(repo.files.iter().all(|file| valid_file(file)),"Unsupported remote artifact filename");
    // Never use an existing directory: failures cannot overwrite a prior snapshot.
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)] { use std::os::unix::fs::DirBuilderExt; builder.mode(0o700); }
    builder.create(destination)?;
    let result = (|| -> Result<()> {
        use ureq::tls::{TlsConfig,TlsProvider};
        let agent = ureq::Agent::config_builder()
            .tls_config(TlsConfig::builder().provider(TlsProvider::NativeTls).build())
            .https_only(true).max_redirects(8)
            .timeout_global(Some(Duration::from_secs(60*60)))
            .build().new_agent();
        let mut remaining = max_bytes;
        for relative in &repo.files {
            let path = destination.join(relative);
            fs::create_dir_all(path.parent().context("Artifact parent")?)?;
            let mut output = File::options().create_new(true).write(true).open(&path)?;
            let url = format!("https://huggingface.co/{}/resolve/{}/{}",repo.id,repo.revision,relative);
            // Public artifacts only. No credentials, arbitrary URLs or Python execution.
            let mut response = agent.get(&url).call().map_err(|_| anyhow::anyhow!("Artifact download failed: {relative}"))?;
            ensure!(response.status().is_success(),"Artifact download failed");
            if let Some(n) = response.headers().get("content-length").and_then(|h| h.to_str().ok()).and_then(|s| s.parse::<u64>().ok()) {
                ensure!(n <= remaining,"Artifact byte ceiling exceeded");
            }
            let mut reader = response.body_mut().as_reader();
            let mut hash = Sha256::new(); let mut buf = [0u8;64*1024];
            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 { break; }
                if n as u64 > remaining { bail!("Artifact byte ceiling exceeded"); }
                remaining -= n as u64; hash.update(&buf[..n]); output.write_all(&buf[..n])?;
            }
            output.sync_all()?;
            if let Some(expected) = repo.sha256.get(relative) {
                ensure!(format!("{:x}",hash.finalize()).eq_ignore_ascii_case(expected),"Artifact digest mismatch");
            }
        }
        Ok(())
    })();
    if result.is_err() { let _ = fs::remove_dir_all(destination); }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn remote_paths_are_restricted() {
        assert!(valid_file("onnx/weights.onnx_data"));
        for s in ["../x","a?x","a#x","a%2fx","/a","a:b","a\\b"] { assert!(!valid_file(s)); }
    }
}
