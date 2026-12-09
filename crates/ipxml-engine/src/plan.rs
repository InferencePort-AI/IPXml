//! Conservative compile-time definite-assignment analysis and last-use plan.
//! Control flow is validated, but automatic reclamation is limited to linear
//! pipelines so a loop-carried value cannot accidentally be freed.
use std::collections::HashSet;
use anyhow::{Result,ensure};
use serde_json::{Value,json};
use crate::recipe::{Recipe,Step};

pub struct Plan { pub live_after: Vec<HashSet<String>>, declared_steps: usize, reclaim: bool }

impl Plan {
    pub fn summary(&self)->Value {
        json!({"declared_steps":self.declared_steps,"reclaim_unused":self.reclaim,
            "live_after_counts":self.live_after.iter().map(HashSet::len).collect::<Vec<_>>()})
    }
}

pub fn compile(recipe:&Recipe)->Result<Plan> {
    let mut defined=recipe.inputs.keys().cloned().collect::<HashSet<_>>();
    let mut count=0;
    analyze(&recipe.pipeline,&mut defined,&mut count)?;
    for src in recipe.outputs.values() { ensure!(defined.contains(src),"Recipe output references undefined value {src}"); }
    let mut live_after=Vec::new();
    if recipe.reclaim_unused {
        ensure!(!recipe.pipeline.iter().any(|s|matches!(s,Step::Repeat{..}|Step::If{..})),"Automatic reclamation currently requires a straight-line recipe");
        let mut live=recipe.outputs.values().cloned().collect::<HashSet<_>>();
        for step in recipe.pipeline.iter().rev() {
            live_after.push(live.clone());
            let (reads,writes)=dependencies(step);
            for w in writes { live.remove(w); }
            for r in reads { live.insert(r.to_owned()); }
        }
        live_after.reverse();
    }
    Ok(Plan{live_after,declared_steps:count,reclaim:recipe.reclaim_unused})
}

fn analyze(steps:&[Step],defined:&mut HashSet<String>,count:&mut usize)->Result<()> {
    for step in steps {
        *count+=1;
        match step {
            Step::Repeat{steps,until,count:iterations,index}=>{
                let mut body=defined.clone();
                if let Some(i)=index {ensure!(!i.is_empty()&&i.len()<=128,"Invalid loop index");body.insert(i.clone());}
                analyze(steps,&mut body,count)?;
                if let Some(c)=until { ensure!(body.contains(&c.source),"Undefined loop condition {}",c.source); }
                // The loop executes at least once, but an input needed at the start
                // of iteration 2 must still exist at the end of iteration 1.
                let mut second=body.clone(); let mut ignored=0;
                if *iterations>1 {if let Some(i)=index{second.insert(i.clone());}analyze(steps,&mut second,&mut ignored)?;}
                if *iterations>1 {
                    // The loop may stop after the first or a later iteration.
                    // Analyze the second exit as well, including its condition.
                    if let Some(c)=until {ensure!(second.contains(&c.source),"Undefined loop condition {}",c.source);}
                    body=body.intersection(&second).cloned().collect();
                }
                *defined=body;
            }
            Step::If{condition,then,otherwise}=>{
                ensure!(defined.contains(&condition.source),"Undefined branch condition {}",condition.source);
                let mut a=defined.clone(); let mut b=defined.clone();
                analyze(then,&mut a,count)?; analyze(otherwise,&mut b,count)?;
                *defined=a.intersection(&b).cloned().collect();
            }
            _=>{
                let (reads,writes)=dependencies(step);
                for r in reads { ensure!(defined.contains(r),"Step {} reads undefined value {r}",*count); }
                if let Step::Drop{source}=step { defined.remove(source); }
                for w in writes {
                    ensure!(!w.is_empty() && w.len()<=128,"Invalid slot name");
                    defined.insert(w.to_owned());
                }
            }
        }
    }
    Ok(())
}

fn dependencies(step:&Step)->(Vec<&str>,Vec<&str>) {
    match step {
        Step::Constant{output,..}|Step::Fill{output,..}|Step::Noise{output,..}=>(vec![],vec![output]),
        Step::Copy{source,output}|Step::Alias{source,output}|Step::Transform{source,output,..}|
        Step::Cast{source,output,..}|Step::Reshape{source,output,..}|Step::ShapeOf{source,output}|
        Step::Slice{source,output,..}|Step::ImageDecode{source,output,..}|Step::AudioDecode{source,output,..}|
        Step::Decode{source,output,..}|Step::Sample{source,output,..}|Step::Stft{source,output,..}|Step::Mel{source,output,..}|Step::LogMel{source,output,..}|Step::FormatChat{source,output,..}|Step::ImageProcessor{source,output,..}|Step::PadOrTrim{source,output,..}|Step::Classify{source,output,..}|Step::ImageEncode{source,output,..}|Step::AudioEncode{source,output,..}=>(vec![source],vec![output]),
        Step::Drop{source}|Step::Emit{source,..}=>(vec![source],vec![]),
        Step::Infer{inputs,outputs,..}=>(inputs.values().map(String::as_str).collect(),outputs.values().map(String::as_str).collect()),
        Step::BoundInfer{inputs,outputs,..}=>(inputs.values().map(String::as_str).collect(),outputs.values().map(|o|o.slot.as_str()).collect()),
        Step::Generate{initial_token,cache,inputs,attention,position,output,..}=>{
            let mut reads=vec![initial_token.as_str()];
            reads.extend(cache.values().map(|c|c.initial.as_str()));
            reads.extend(inputs.values().map(String::as_str));
            if let Some(a)=attention {reads.push(&a.initial);}
            if let Some(p)=position {reads.push(&p.start);}
            (reads,vec![output])
        }
        Step::Parallel{graphs}=>(graphs.iter().flat_map(|g|g.inputs.values().map(String::as_str)).collect(),graphs.iter().flat_map(|g|g.outputs.values().map(String::as_str)).collect()),
        Step::Concat{sources,output,..}=>(sources.iter().map(String::as_str).collect(),vec![output]),
        Step::Range{start,stop,output,..}=>(vec![start,stop],vec![output]),
        Step::Gather{source,indices,output,..}=>(vec![source,indices],vec![output]),
        Step::ReshapeFrom{source,shape,output}=>(vec![source,shape],vec![output]),
        Step::FillFrom{shape,output,..}=>(vec![shape],vec![output]),
        Step::DdimFrom{sample,prediction,alpha,previous_alpha,output,..}=>(vec![sample,prediction,alpha,previous_alpha],vec![output]),
        Step::IntBinary{left,right,output,..}|Step::Compare{left,right,output,..}|Step::Matmul{left,right,output}|Step::Binary{left,right,output,..}=>(vec![left,right],vec![output]),
        Step::SequenceMeta{mask,attention,position}=>(vec![mask],vec![attention,position]),
        Step::MaskedMean{source,mask,output}=>(vec![source,mask],vec![output]),
        Step::Guidance{unconditioned,conditioned,output,..}=>(vec![unconditioned,conditioned],vec![output]),
        Step::Ddim{sample,prediction,output,..}=>(vec![sample,prediction],vec![output]),
        Step::Nms{boxes,scores,output,..}=>(vec![boxes,scores],vec![output]),
        Step::Tokenize{source,pair,output,mask,token_type_ids,..}=>{
            let mut r=vec![source.as_str()]; if let Some(p)=pair {r.push(p);}
            let mut w=vec![output.as_str(),mask.as_str()]; if let Some(t)=token_type_ids {w.push(t);}
            (r,w)
        }
        Step::Repeat{..}|Step::If{..}=>(vec![],vec![]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_undefined_reference() {
        let r:Recipe=serde_yaml::from_str("name: x\nrecipe_version: 1\nmodels: {m: {path: m.onnx}}\ninputs: {x: {type: float32}}\npipeline: [{op: copy, source: missing, output: y}]\noutputs: {y: y}").unwrap();
        assert!(compile(&r).is_err());
    }
    #[test]
    fn retains_only_future_values() {
        let r:Recipe=serde_yaml::from_str("name: x\nrecipe_version: 1\nreclaim_unused: true\nmodels: {m: {path: m.onnx}}\ninputs: {x: {type: float32}}\npipeline: [{op: copy, source: x, output: y}, {op: copy, source: y, output: z}]\noutputs: {z: z}").unwrap();
        let p=compile(&r).unwrap();
        assert_eq!(p.live_after[0],HashSet::from(["y".to_owned()]));
        assert_eq!(p.live_after[1],HashSet::from(["z".to_owned()]));
    }
}
