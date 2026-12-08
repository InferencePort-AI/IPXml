use std::{fs, io::Write, path::PathBuf, sync::atomic::{AtomicU64, Ordering}};
use anyhow::{bail, Context};
pub use ipxml_engine::finite_number;

pub fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
        .replace('"', "&quot;").replace('\'', "&#39;")
}

#[derive(Default)]
pub struct Uploads {
    dir: Option<PathBuf>,
    count: u32,
}

static NEXT: AtomicU64 = AtomicU64::new(0);

impl Uploads {
    pub fn write(&mut self, bytes: &[u8], filename: &str) -> anyhow::Result<String> {
        if self.count >= 32 { bail!("Too many uploads"); }
        if self.dir.is_none() {
            let mut made = None;
            for _ in 0..32 {
                let seq = NEXT.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!("ipxml-{}-{seq}", std::process::id()));
                let mut builder = fs::DirBuilder::new();
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt;
                    builder.mode(0o700);
                }
                match builder.create(&path) {
                    Ok(()) => { made = Some(path); break; }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(e.into()),
                }
            }
            self.dir = Some(made.context("Unable to create private upload directory")?);
        }
        let ext = filename.rsplit_once('.').map(|(_, ext)| ext)
            .filter(|ext| !ext.is_empty() && ext.len() <= 10 && ext.bytes().all(|b| b.is_ascii_alphanumeric()))
            .unwrap_or("bin");
        let path = self.dir.as_ref().unwrap().join(format!("upload-{}.{ext}", self.count));
        self.count += 1;
        let mut file = fs::OpenOptions::new().create_new(true).write(true).open(&path)?;
        file.write_all(bytes)?;
        Ok(path.to_string_lossy().into_owned())
    }
}

impl Drop for Uploads {
    fn drop(&mut self) {
        if let Some(dir) = &self.dir { let _ = fs::remove_dir_all(dir); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn html_is_escaped() {
        assert_eq!(escape("<&\"'>"), "&lt;&amp;&quot;&#39;&gt;");
    }
    #[test]
    fn strict_json_vector() {
        let app = ipxml_schema::load_ipxml_from_str("name: Test\nmodel: {path: a.onnx}\ninputs:\n - {id: x, label: X, type: number_list, tensor: {shape: [1, 2]}}\n").unwrap();
        assert!(ipxml_engine::parse_inputs(&app, r#"{"x":[1,2]}"#).is_ok());
        assert!(ipxml_engine::parse_inputs(&app, r#"{"x":[1]}"#).is_err());
        assert!(ipxml_engine::parse_inputs(&app, r#"{"x":[1,2],"other":0}"#).is_err());
    }
    #[test]
    fn uploads_are_removed() {
        let path = {
            let mut uploads = Uploads::default();
            let path = uploads.write(b"example", "../../unsafe.png").unwrap();
            assert!(PathBuf::from(&path).is_file());
            path
        };
        assert!(!PathBuf::from(path).exists());
    }
}
