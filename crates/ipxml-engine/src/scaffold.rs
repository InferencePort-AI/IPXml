//! Generate a working, editable recipe from a trusted staged ONNX graph.
//! Do not infer model-specific semantics from tensor names alone.
use anyhow::{Result,Context,ensure,bail,anyhow};
use std::{path::Path,collections::BTreeMap};
use ort::{session::Session,value::ValueType};
use serde_json::{Value,json};
use crate::recipe::{Recipe,DType};

pub fn scaffold(root:&Path,relative:&str,name:&str,profile:&str,tokenizer:Option<&str>,max_length:usize)->Result<Recipe>{
    ipxml_schema::validate_relative_path(relative).map_err(anyhow::Error::msg)?;
    let root=root.canonicalize()?;
    let file=root.join(relative).canonicalize()?;
    ensure!(file.starts_with(&root)&&file.is_file(),"Graph must be a regular file inside the artifact root");
    let session=Session::builder()?.with_intra_threads(1).map_err(|e|anyhow!("Session configuration: {e}"))?.commit_from_file(file)?;
    let mut inputs=BTreeMap::<String,Value>::new();
    let mut bindings=BTreeMap::<String,String>::new();
    let mut graph_outputs=BTreeMap::<String,String>::new();
    let mut outputs=BTreeMap::<String,String>::new();
    let mut pipeline=Vec::new();
    for (i,outlet) in session.inputs().iter().enumerate(){
        let (dtype,shape)=tensor_signature(outlet.dtype())?;
        let slot=format!("input_{i}");
        inputs.insert(slot.clone(),json!({"type":dtype,"shape":shape}));
        bindings.insert(outlet.name().to_owned(),slot);
    }
    for (i,outlet) in session.outputs().iter().enumerate(){
        tensor_signature(outlet.dtype())?;
        let slot=format!("output_{i}");
        graph_outputs.insert(outlet.name().to_owned(),slot.clone());
        outputs.insert(outlet.name().to_owned(),slot);
    }
    match profile{
        "raw"=>pipeline.push(json!({"op":"infer","model":"graph","inputs":bindings,"outputs":graph_outputs})),
        "embedding"=>{
            let tok=tokenizer.context("Embedding scaffold requires --tokenizer")?;
            ipxml_schema::validate_relative_path(tok).map_err(anyhow::Error::msg)?;
            let path=root.join(tok).canonicalize()?;
            ensure!(path.starts_with(&root)&&path.is_file(),"Tokenizer must be staged inside artifact root");
            ensure!((1..=32768).contains(&max_length),"Invalid maximum token length");
            bindings.clear();inputs.clear();graph_outputs.clear();outputs.clear();
            inputs.insert("text".into(),json!({"type":"string"}));
            for outlet in session.inputs(){
                let (dtype,shape)=tensor_signature(outlet.dtype())?;
                ensure!(dtype==DType::Int64&&shape.len()==2&&(shape[0]==0||shape[0]==1),"Embedding profile expects rank-two int64 graph inputs");
                ensure!(shape[1]==0||shape[1]==max_length,"Fixed token length must equal --max-length");
                ensure!(matches!(outlet.name(),"input_ids"|"attention_mask"|"token_type_ids"),"Unknown embedding input {}; use raw scaffold",outlet.name());
                bindings.insert(outlet.name().to_owned(),outlet.name().to_owned());
            }
            ensure!(bindings.contains_key("input_ids")&&bindings.contains_key("attention_mask"),"Embedding profile needs input_ids and attention_mask");
            let hidden=session.outputs().iter().find(|o|o.name()=="last_hidden_state").context("No last_hidden_state; use raw profile")?;
            let (dtype,shape)=tensor_signature(hidden.dtype())?;
            ensure!(dtype==DType::Float32&&shape.len()==3,"Expected rank-three float32 hidden state");
            let fixed=session.inputs().iter().any(|i|tensor_signature(i.dtype()).is_ok_and(|(_,s)|s[1]!=0));
            pipeline.push(json!({"op":"tokenize","source":"text","tokenizer":tok,"output":"input_ids","mask":"attention_mask","token_type_ids":"token_type_ids","max_length":max_length,"pad_to_max":fixed}));
            pipeline.push(json!({"op":"infer","model":"graph","inputs":bindings,"outputs":{"last_hidden_state":"hidden"}}));
            pipeline.push(json!({"op":"masked_mean","source":"hidden","mask":"attention_mask","output":"pooled"}));
            pipeline.push(json!({"op":"transform","source":"pooled","output":"embedding","operations":[{"op":"l2_normalize","axis":-1}]}));
            outputs.insert("embedding".into(),"embedding".into());
        }
        _=>bail!("Unknown scaffold profile"),
    }
    let recipe:Recipe=serde_json::from_value(json!({"name":name,"recipe_version":1,"reclaim_unused":true,"strict_types":true,"models":{"graph":{"path":relative}},"inputs":inputs,"pipeline":pipeline,"outputs":outputs}))?;
    recipe.validate()?;
    Ok(recipe)
}

pub(crate) fn tensor_signature(value:&ValueType)->Result<(DType,Vec<usize>)>{
    let ValueType::Tensor{ty,shape,..}=value else{bail!("Only dense tensors can be scaffolded")};
    // Match the backend's public enum representation, not graph names.
    let dtype=match format!("{ty:?}").as_str(){
        "Float32"=>DType::Float32,"Float64"=>DType::Float64,"Float16"=>DType::Float16,"Bfloat16"|"BFloat16"=>DType::Bfloat16,
        "Int64"=>DType::Int64,"Int32"=>DType::Int32,"Int8"=>DType::Int8,"Uint8"=>DType::Uint8,"Bool"=>DType::Bool,
        other=>bail!("Unsupported graph tensor dtype {other}"),
    };
    let shape=shape.iter().map(|&d|if d<0{Ok(0)}else{usize::try_from(d).context("Dimension overflow")}).collect::<Result<Vec<_>>>()?;
    ensure!(shape.len()<=8,"Unsupported tensor rank");
    Ok((dtype,shape))
}
