//! Deliberately narrow tokenizer.json compatibility. Fail closed on unsupported
//! configurations rather than silently approximating a model's tokenizer.
use std::collections::{HashMap, HashSet};
use anyhow::{Context, Result, ensure};
use serde_json::Value;

pub struct WordPiece {
    vocab: HashMap<String,i64>, reverse: HashMap<i64,String>, unknown: i64,
    prefix: String, lowercase: bool, cls: Option<i64>, sep: Option<i64>, pad: Option<i64>, special: HashSet<i64>,
    max_chars: usize,
}

impl WordPiece {
    pub fn load(raw: &str) -> Result<Self> {
        let cfg: Value = serde_json::from_str(raw)?;
        let model = &cfg["model"];
        ensure!(model["type"] == "WordPiece", "Only WordPiece tokenizer models are currently supported");
        let vocab: HashMap<String,i64> = serde_json::from_value(model["vocab"].clone())?;
        ensure!(!vocab.is_empty() && vocab.len() <= 500_000 && vocab.values().all(|&v| v>=0), "Invalid vocabulary");
        let reverse: HashMap<i64,String> = vocab.iter().map(|(k,&v)| (v,k.clone())).collect();
        ensure!(reverse.len() == vocab.len(), "Duplicate token IDs");
        let unknown = *vocab.get(model["unk_token"].as_str().context("Missing unk_token")?).context("Missing unknown vocabulary token")?;
        let prefix = model["continuing_subword_prefix"].as_str().unwrap_or("##").to_string();
        let max_chars = model["max_input_chars_per_word"].as_u64().unwrap_or(100) as usize;
        ensure!(!prefix.is_empty() && (1..=256).contains(&max_chars), "Unsupported WordPiece configuration");
        // Support an explicit whitespace/ASCII punctuation subset only.
        let normalizer = &cfg["normalizer"];
        let lowercase = if normalizer.is_null() { false } else {
            ensure!(normalizer["type"] == "Lowercase", "Unsupported tokenizer normalizer (use a supported configuration)");
            true
        };
        let pre = &cfg["pre_tokenizer"];
        ensure!(pre["type"] == "Whitespace" || pre["type"] == "WhitespaceSplit", "Unsupported pre-tokenizer");
        // WhitespaceSplit and Whitespace differ for punctuation; limit to whitespace-separated
        // alphanumeric ASCII text so neither produces ambiguous token boundaries.
        ensure!(cfg["post_processor"].is_null(), "Tokenizer post_processor unsupported; use explicit CLS/SEP tokens");
        ensure!(cfg["decoder"].is_null() || (cfg["decoder"]["type"] == "WordPiece" && cfg["decoder"]["prefix"].as_str().unwrap_or("##") == prefix && cfg["decoder"]["cleanup"].as_bool().unwrap_or(false) == false), "Unsupported decoder");
        ensure!(cfg["truncation"].is_null() && cfg["padding"].is_null(), "Declare truncation/padding in recipe instead");
        let cls = vocab.get("[CLS]").copied(); let sep = vocab.get("[SEP]").copied(); let pad = vocab.get("[PAD]").copied();
        let mut special: HashSet<_> = [cls,sep,pad].into_iter().flatten().collect();
        if let Some(tokens) = cfg["added_tokens"].as_array() {
            for t in tokens {
                let content = t["content"].as_str().context("Invalid added token")?;
                let id = t["id"].as_i64().context("Invalid added token id")?;
                ensure!(t["special"] == true && vocab.get(content) == Some(&id), "Unsupported added token");
                special.insert(id);
            }
        }
        Ok(Self { vocab,reverse,unknown,prefix,lowercase,cls,sep,pad,special,max_chars })
    }

    pub fn encode(&self, text: &str, max: usize, pad: bool, special: bool) -> Result<(Vec<i64>,Vec<i64>)> {
        ensure!(text.len() <= 1024 * 1024 && text.bytes().all(|b| b.is_ascii_alphanumeric() || b.is_ascii_whitespace()), "Tokenizer preview supports ASCII alphanumeric whitespace-separated text only");
        let reserve = if special { 2 } else { 0 };
        ensure!(max >= reserve && max > 0, "Token budget too small");
        let mut ids = Vec::new();
        if special { ids.push(self.cls.context("Missing CLS token")?); }
        let limit = max - if special { 1 } else { 0 };
        for word in text.split_ascii_whitespace() {
            if ids.len() >= limit { break; }
            let word = if self.lowercase { word.to_ascii_lowercase() } else { word.to_string() };
            let mut pieces = Vec::new(); let mut start = 0;
            if word.len() <= self.max_chars {
                while start < word.len() {
                    let mut found = None;
                    for end in (start+1..=word.len()).rev() {
                        let token = if start == 0 { word[start..end].to_string() } else { format!("{}{}",self.prefix,&word[start..end]) };
                        if let Some(&id) = self.vocab.get(&token) { found=Some((id,end)); break; }
                    }
                    if let Some((id,end)) = found { pieces.push(id); start=end; }
                    else { pieces.clear(); break; }
                }
            }
            if pieces.is_empty() { pieces.push(self.unknown); }
            ids.extend(pieces.into_iter().take(limit-ids.len()));
        }
        if special { ids.push(self.sep.context("Missing SEP token")?); }
        ensure!(!ids.is_empty(), "Empty tokenization");
        let mut mask = vec![1;ids.len()];
        if pad { ids.resize(max,self.pad.context("Missing PAD token")?); mask.resize(max,0); }
        Ok((ids,mask))
    }

    pub fn decode(&self, ids: &[i64]) -> Result<String> {
        let mut out = String::new();
        for id in ids {
            if self.special.contains(id) && *id != self.unknown { continue; }
            let token = self.reverse.get(id).context("Unknown token ID")?;
            if let Some(suffix) = token.strip_prefix(&self.prefix) { out.push_str(suffix); }
            else { if !out.is_empty() { out.push(' '); } out.push_str(token); }
            ensure!(out.len() <= 1024 * 1024, "Decoded text too large");
        }
        Ok(out)
    }
}
