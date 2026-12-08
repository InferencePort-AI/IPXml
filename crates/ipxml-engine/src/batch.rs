//! Strict single-graph batching contract. Opt-in is a promise by the model
//! author that examples are independent along axis zero.
use anyhow::{Result,ensure,Context};
use serde_json::{Value,json};
use crate::recipe::{Recipe,Step,DType};

pub fn validate(recipe:&Recipe)->Result<()> {
    ensure!(recipe.pipeline.len()==1 && recipe.models.len()==1,"Batchable recipes require one graph invocation");
    let Step::Infer{inputs,outputs,..}=&recipe.pipeline[0] else {anyhow::bail!("Batchable recipe must contain only infer")};
    ensure!(inputs.values().all(|v|recipe.inputs.contains_key(v)) && recipe.outputs.values().all(|v|outputs.values().any(|o|o==v)),"Batchable graph must directly map declared tensors");
    for input in recipe.inputs.values() {
        ensure!(!matches!(input.dtype,DType::String|DType::Bytes|DType::Messages),"Batchable inputs must be numeric");
        let shape=input.shape.as_ref().context("Batchable input needs declared shape")?;
        ensure!(!shape.is_empty() && shape[0]==0 && shape[1..].iter().all(|&d|d>0),"Batchable input shape must be [0,fixed...]");
    }
    Ok(())
}

// Merge only single-example requests with the same declared, fixed inner shape.
// Any ambiguous or malformed request is rejected before entering the batch.
pub fn merge(recipe:&Recipe, requests:&[Value])->Result<Value> {
    ensure!(!requests.is_empty() && requests.len()<=32,"Invalid batch length");
    let mut merged=serde_json::Map::new();
    for (name,input) in &recipe.inputs {
        let shape=input.shape.as_ref().context("Missing batch shape")?;
        let size=shape[1..].iter().try_fold(1usize,|a,&b|a.checked_mul(b).context("Batch shape overflow"))?;
        ensure!(size.checked_mul(requests.len()).is_some_and(|n|n<=crate::MAX_TENSOR_ELEMENTS),"Batch element limit");
        let mut data=Vec::new();
        let mut single_shape=shape.clone(); single_shape[0]=1;
        for req in requests {
            let obj=req.as_object().context("Expected input object")?;
            ensure!(obj.len()==recipe.inputs.len(),"Input count mismatch");
            let v=obj.get(name).context("Missing batch input")?;
            let items=if let Some(t)=v.as_object() {
                let concrete:Vec<usize>=serde_json::from_value(t.get("shape").context("Missing shape")?.clone())?;
                ensure!(concrete==single_shape,"Each batched request must have batch size one");
                if let Some(dtype)=t.get("dtype") {ensure!(*dtype==serde_json::to_value(input.dtype)?,"Batch dtype mismatch");}
                ensure!(t.keys().all(|k|["shape","dtype","data"].contains(&k.as_str())),"Unknown tensor field");
                t.get("data").and_then(Value::as_array).context("Missing data")?
            } else {v.as_array().context("Expected flat array or tensor object")?};
            ensure!(items.len()==size,"Batch element count mismatch");
            ensure!(items.iter().all(|v|valid_number(input.dtype,v)),"Invalid batch input dtype");
            data.extend(items.iter().cloned());
        }
        let mut dims=shape.clone();dims[0]=requests.len();
        merged.insert(name.clone(),json!({"dtype":input.dtype,"shape":dims,"data":data}));
    }
    Ok(Value::Object(merged))
}

pub fn split(response:Value,n:usize)->Result<Vec<Value>> {
    let outputs=response["outputs"].as_object().context("Missing batched output")?;
    let mut rows=vec![serde_json::Map::new();n];
    for (name,t) in outputs {
        let mut shape:Vec<usize>=serde_json::from_value(t["shape"].clone())?;
        ensure!(!shape.is_empty() && shape[0]==n,"Graph output does not preserve batch axis");
        let data=t["data"].as_array().context("Expected tensor data")?;
        let size=shape[1..].iter().try_fold(1usize,|a,&b|a.checked_mul(b).context("Batch shape overflow"))?;
        ensure!(size.checked_mul(n)==Some(data.len()),"Batch output length mismatch");
        shape[0]=1;
        for (i,row) in rows.iter_mut().enumerate() {
            row.insert(name.clone(),json!({"dtype":t["dtype"],"shape":shape,"data":&data[i*size..(i+1)*size]}));
        }
    }
    Ok(rows.into_iter().map(|row|json!({"outputs":row,"timing":response["timing"],"batch_size":n})).collect())
}

fn valid_number(dtype:DType,v:&Value)->bool{
    match dtype{
        DType::Float32=>v.as_f64().is_some_and(|x|(x as f32).is_finite()),
        DType::Float64=>v.as_f64().is_some_and(f64::is_finite),
        DType::Float16=>v.as_f64().is_some_and(|x|half::f16::from_f64(x).is_finite()),
        DType::Bfloat16=>v.as_f64().is_some_and(|x|half::bf16::from_f64(x).is_finite()),
        DType::Int64=>v.as_i64().is_some(),
        DType::Int32=>v.as_i64().is_some_and(|x|i32::try_from(x).is_ok()),
        DType::Int8=>v.as_i64().is_some_and(|x|i8::try_from(x).is_ok()),
        DType::Uint8=>v.as_u64().is_some_and(|x|u8::try_from(x).is_ok()),
        DType::Bool=>v.is_boolean(),
        _=>false,
    }
}
