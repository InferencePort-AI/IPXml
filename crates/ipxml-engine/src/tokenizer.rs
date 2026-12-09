//! Hugging Face's native Rust tokenizer runtime; no remote code execution.
use anyhow::{Result, Context, ensure, anyhow};
use tokenizers::{Tokenizer, PaddingParams, PaddingStrategy, TruncationParams};

pub struct NativeTokenizer { inner: Tokenizer, default_padding: Option<PaddingParams> }
pub struct Encoded { pub ids: Vec<i64>, pub mask: Vec<i64>, pub types: Vec<i64> }

impl NativeTokenizer {
    pub fn load(raw: &str) -> Result<Self> {
        let inner = Tokenizer::from_bytes(raw.as_bytes()).map_err(|e| anyhow!("Invalid tokenizer: {e}"))?;
        let default_padding = inner.get_padding().cloned();
        Ok(Self { inner, default_padding })
    }
    pub fn encode(&mut self, text: &str, pair: Option<&str>, max_length: usize, pad: bool, pad_token: Option<&str>, special: bool) -> Result<Encoded> {
        ensure!(text.len().saturating_add(pair.map(str::len).unwrap_or(0)) <= 1024 * 1024,"Text exceeds byte limit");
        ensure!((1..=32768).contains(&max_length),"Invalid token length");
        // tokenizers computes a special-token subtraction while configuring
        // truncation even when encode will not add special tokens. Reject an
        // impossible budget before passing it into that native library.
        let overhead = self.inner.get_post_processor().map(|p| {
            use tokenizers::PostProcessor;
            p.added_tokens(pair.is_some())
        }).unwrap_or(0);
        ensure!(max_length>overhead,"Token limit must exceed tokenizer postprocessor overhead");
        let mut truncation = self.inner.get_truncation().cloned().unwrap_or_default();
        truncation.max_length = max_length;
        truncation.stride = 0;
        self.inner.with_truncation(Some(TruncationParams { ..truncation })).map_err(|e| anyhow!("Configure truncation: {e}"))?;
        if pad {
            let mut padding = if let Some(params) = &self.default_padding { params.clone() } else {
                let token = pad_token.or_else(|| ["[PAD]","<pad>"].into_iter().find(|s| self.inner.token_to_id(s).is_some())).context("Declare pad_token or tokenizer padding")?;
                PaddingParams { pad_id: self.inner.token_to_id(token).context("Unknown pad token")?, pad_token: token.to_owned(), ..Default::default() }
            };
            if let Some(token) = pad_token { padding.pad_id = self.inner.token_to_id(token).context("Unknown pad token")?; padding.pad_token=token.to_owned(); }
            padding.strategy = PaddingStrategy::Fixed(max_length);
            padding.pad_to_multiple_of = None;
            self.inner.with_padding(Some(padding));
        } else { self.inner.with_padding(None); }
        let encoded = match pair { Some(other) => self.inner.encode((text,other),special), None => self.inner.encode(text,special) }.map_err(|e| anyhow!("Tokenization failed: {e}"))?;
        ensure!(encoded.len() > 0 && encoded.len() <= max_length,"Invalid tokenization length");
        Ok(Encoded { ids: encoded.get_ids().iter().map(|&x| i64::from(x)).collect(), mask: encoded.get_attention_mask().iter().map(|&x| i64::from(x)).collect(), types: encoded.get_type_ids().iter().map(|&x| i64::from(x)).collect() })
    }
    pub fn decode(&self, ids: &[i64]) -> Result<String> {
        ensure!(ids.len() <= 32768,"Too many tokens");
        let ids = ids.iter().map(|&x| u32::try_from(x).context("Invalid token id")).collect::<Result<Vec<_>>>()?;
        let text = self.inner.decode(&ids,true).map_err(|e| anyhow!("Decode failed: {e}"))?;
        ensure!(text.len() <= 1024*1024,"Decoded text exceeds limit");
        Ok(text)
    }
}
