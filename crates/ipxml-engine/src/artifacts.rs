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


/// Content lock for a prepared, trusted, immutable deployment snapshot.
/// The lock itself must be delivered through a trusted control-plane channel.
/// This does not sandbox native model execution.
#[derive(serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactLock {
    version:u32,
    recipe_sha256:String,
    files:std::collections::BTreeMap<String,LockedFile>,
}
#[derive(serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LockedFile { bytes:u64, sha256:String }

fn hash_file(path:&Path)->Result<LockedFile>{
    ensure!(fs::metadata(path)?.is_file(),"Artifact lock requires a regular file");
    let mut file=File::open(path)?;
    let mut digest=Sha256::new();let mut bytes=0u64;let mut buf=[0u8;64*1024];
    loop{
        let n=file.read(&mut buf)?;if n==0{break;}
        bytes=bytes.checked_add(n as u64).context("Artifact length overflow")?;
        digest.update(&buf[..n]);
    }
    Ok(LockedFile{bytes,sha256:format!("{:x}",digest.finalize())})
}

// Reject symlinks in every component, including intermediate directories.
// The root is required to be immutable during the verification/load handoff.
fn locked_path(root:&Path,relative:&str)->Result<std::path::PathBuf>{
    ipxml_schema::validate_relative_path(relative).map_err(anyhow::Error::msg)?;
    let mut path=root.to_path_buf();
    for part in Path::new(relative).components(){
        path.push(part);
        ensure!(!fs::symlink_metadata(&path)?.file_type().is_symlink(),"Artifact symlink is not allowed");
    }
    ensure!(path.is_file()&&path.canonicalize()?.starts_with(root),"Artifact must be a regular file inside the root");
    Ok(path)
}
impl ArtifactLock {
    pub fn create(recipe_path:&Path,root:&Path,files:&[String])->Result<Self>{
        let recipe=crate::recipe::read_recipe(recipe_path)?;
        let root=root.canonicalize()?;
        let declared=recipe.repository.as_ref().map(|r|r.files.clone()).unwrap_or_default();
        let mut names=std::collections::BTreeSet::new();
        names.extend(declared);names.extend(files.iter().cloned());
        names.extend(recipe.models.values().map(|m|m.path.clone()));
        // Explicit local sidecars and processor/tokenizer files may be supplied
        // as additional lock inputs. Every referenced file should be included.
        collect_recipe_files(&recipe.pipeline,&mut names);
        ensure!(!names.is_empty()&&names.len()<=1024,"Invalid artifact lock file count");
        let mut entries=std::collections::BTreeMap::new();
        for name in names{entries.insert(name.clone(),hash_file(&locked_path(&root,&name)?)?);}
        let lock=Self{version:1,recipe_sha256:hash_file(recipe_path)?.sha256,files:entries};
        lock.verify(recipe_path,&root)?;
        Ok(lock)
    }
    pub fn read(path:&Path)->Result<Self>{
        let mut raw=String::new();File::open(path)?.take(1024*1024+1).read_to_string(&mut raw)?;
        ensure!(raw.len()<=1024*1024,"Artifact lock exceeds byte limit");
        Ok(serde_json::from_str(&raw)?)
    }
    pub fn write_new(&self,path:&Path)->Result<()>{
        let data=serde_json::to_vec_pretty(self)?;
        ensure!(data.len()<=1024*1024,"Artifact lock exceeds byte limit");
        let mut file=File::options().create_new(true).write(true).open(path)?;
        file.write_all(&data)?;file.sync_all()?;Ok(())
    }
    pub fn verify(&self,recipe_path:&Path,root:&Path)->Result<()>{
        ensure!(self.version==1&&!self.files.is_empty()&&self.files.len()<=1024,"Unsupported artifact lock");
        let recipe=crate::recipe::read_recipe(recipe_path)?;
        ensure!(hash_file(recipe_path)?.sha256==self.recipe_sha256,"Recipe digest mismatch");
        let mut required=std::collections::BTreeSet::new();
        required.extend(recipe.models.values().map(|m|m.path.clone()));
        if let Some(repository)=&recipe.repository{required.extend(repository.files.iter().cloned());}
        collect_recipe_files(&recipe.pipeline,&mut required);
        ensure!(required.iter().all(|p|self.files.contains_key(p)),"Lock does not include all declared artifacts");
        let root=root.canonicalize()?;
        for (name,expected) in &self.files{
            let actual=hash_file(&locked_path(&root,name)?)?;
            ensure!(actual.bytes==expected.bytes&&actual.sha256==expected.sha256,"Artifact content mismatch: {name}");
        }
        Ok(())
    }
    pub fn fingerprint(&self)->Result<String>{
        Ok(format!("{:x}",Sha256::digest(serde_json::to_vec(self)?)))
    }
}
fn collect_recipe_files(steps:&[crate::recipe::Step],out:&mut std::collections::BTreeSet<String>){
    use crate::recipe::Step;
    for step in steps{
        match step{
            Step::Tokenize{tokenizer,..}|Step::Decode{tokenizer,..}=>{out.insert(tokenizer.clone());}
            Step::ImageProcessor{config,..}=>{out.insert(config.clone());}
            Step::Repeat{steps,..}=>collect_recipe_files(steps,out),
            Step::If{then,otherwise,..}=>{collect_recipe_files(then,out);collect_recipe_files(otherwise,out);}
            _=>{}
        }
    }
}
