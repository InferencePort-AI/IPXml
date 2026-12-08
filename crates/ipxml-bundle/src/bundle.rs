use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use ipxml_schema::{IpxmlApp, validate_relative_path};
use thiserror::Error;
use zip::{ZipWriter, write::FileOptions};

pub const MAX_SCHEMA_BYTES: u64 = 1024 * 1024;
pub const MAX_MODEL_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_ASSET_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum BundleError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Zip error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("Invalid bundle: {0}")]
    Invalid(String),
}

#[derive(Debug, Clone)]
pub struct BundleAsset {
    pub path: String,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct BundleModel {
    pub path: String,
    pub bytes: Vec<u8>,
}

fn limited_read(mut reader: impl Read, max: u64) -> Result<Vec<u8>, BundleError> {
    let mut bytes = Vec::new();
    reader.by_ref().take(max + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max {
        return Err(BundleError::Invalid(format!("Entry exceeds {max} bytes")));
    }
    Ok(bytes)
}

/// Read only files beneath the application's directory, including after symlink resolution.
pub fn read_project_file(base: &Path, path: &str, max: u64) -> Result<Vec<u8>, BundleError> {
    validate_relative_path(path).map_err(BundleError::Invalid)?;
    let root = base.canonicalize()?;
    let full = root.join(path).canonicalize()?;
    if !full.starts_with(&root) || !full.is_file() {
        return Err(BundleError::Invalid(format!("Not a project-local regular file: {path}")));
    }
    limited_read(File::open(full)?, max)
}

pub fn create_bundle<P: AsRef<Path>>(
    output: P,
    app: &IpxmlApp,
    ipxml_source: &str,
    models: &[BundleModel],
    assets: &[BundleAsset],
) -> Result<(), BundleError> {
    ipxml_schema::validate_app(app).map_err(BundleError::Invalid)?;
    if ipxml_source.len() as u64 > MAX_SCHEMA_BYTES {
        return Err(BundleError::Invalid("Schema too large".into()));
    }
    // Reject case-insensitive collisions for portability across operating systems.
    let mut names = HashSet::new();
    for (path, size, max) in models.iter().map(|m| (&m.path, m.bytes.len(), MAX_MODEL_BYTES))
        .chain(assets.iter().map(|a| (&a.path, a.bytes.len(), MAX_ASSET_BYTES))) {
        validate_relative_path(path).map_err(BundleError::Invalid)?;
        if !names.insert(path.to_ascii_lowercase()) || size as u64 > max {
            return Err(BundleError::Invalid(format!("Duplicate or oversized entry: {path}")));
        }
    }
    let output = output.as_ref();
    // Never truncate a source file or overwrite an existing artifact.
    let file = File::options().write(true).create_new(true).open(output)?;
    let result = (|| -> Result<(), BundleError> {
        let mut zip = ZipWriter::new(file);
        let options = FileOptions::default();
        zip.start_file("app.ipxml", options)?;
        zip.write_all(ipxml_source.as_bytes())?;
        for model in models {
            zip.start_file(&model.path, options)?;
            zip.write_all(&model.bytes)?;
        }
        for asset in assets {
            zip.start_file(&asset.path, options)?;
            zip.write_all(&asset.bytes)?;
        }
        zip.finish()?.sync_all()?;
        Ok(())
    })();
    if result.is_err() { let _ = std::fs::remove_file(output); }
    result
}

fn read_entry(path: &Path, name: &str, max: u64) -> Result<Vec<u8>, BundleError> {
    let file = File::open(path)?;
    let mut archive = zip::ZipArchive::new(file)?;
    let mut found = None;
    for index in 0..archive.len() {
        let entry = archive.by_index(index)?;
        if entry.name().eq_ignore_ascii_case(name) {
            if found.is_some() || entry.name() != name || entry.is_dir() {
                return Err(BundleError::Invalid(format!("Ambiguous entry: {name}")));
            }
            found = Some(index);
        }
    }
    let entry = archive.by_index(found.ok_or(zip::result::ZipError::FileNotFound)?)?;
    if entry.size() > max { return Err(BundleError::Invalid(format!("Entry too large: {name}"))); }
    limited_read(entry, max)
}

pub fn read_ipxml_from_bundle<P: AsRef<Path>>(path: P) -> Result<String, BundleError> {
    String::from_utf8(read_entry(path.as_ref(), "app.ipxml", MAX_SCHEMA_BYTES)?)
        .map_err(|e| BundleError::Invalid(e.to_string()))
}

pub fn read_asset_from_bundle<P: AsRef<Path>>(
    path: P, asset_path: &str,
) -> Result<Vec<u8>, BundleError> {
    validate_relative_path(asset_path).map_err(BundleError::Invalid)?;
    read_entry(path.as_ref(), asset_path, MAX_ASSET_BYTES)
}

pub fn read_model_from_bundle<P: AsRef<Path>>(
    path: P, model_path: &str,
) -> Result<Vec<u8>, BundleError> {
    validate_relative_path(model_path).map_err(BundleError::Invalid)?;
    read_entry(path.as_ref(), model_path, MAX_MODEL_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_read() {
        assert!(limited_read(&b"1234"[..], 3).is_err());
        assert_eq!(limited_read(&b"123"[..], 3).unwrap(), b"123");
    }
}
