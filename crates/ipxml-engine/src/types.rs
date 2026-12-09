//! Conservative static checks. Unknown dimensions and unsupported shape
//! inference remain unknown; ORT and the operation runtime still validate them.
use std::collections::{BTreeMap,HashMap};
use anyhow::{Result,Context,ensure,bail};
use ort::session::Session;
use crate::recipe::{DType,Recipe,Step};
use crate::scaffold::tensor_signature;

#[derive(Clone,Debug,PartialEq,Eq)]
enum Kind{
    Tensor{dtype:DType,shape:Option<Vec<usize>>,device:bool},
    Text,Bytes,Messages,Json,Unknown,
}
fn kind(dtype:DType,shape:Option<Vec<usize>>)->Kind{
    match dtype{
        DType::String=>Kind::Text,DType::Bytes=>Kind::Bytes,DType::Messages=>Kind::Messages,
        _=>Kind::Tensor{dtype,shape,device:false},
    }
}
fn tensor(dtype:DType,shape:Option<Vec<usize>>)->Kind{kind(dtype,shape)}
type State=HashMap<String,Kind>;
fn read<'a>(s:&'a State,name:&str)->Result<&'a Kind>{s.get(name).with_context(||format!("Undefined slot {name}"))}
fn expect(s:&State,name:&str,wanted:&Kind)->Result<()>{
    let found=read(s,name)?;
    if matches!(found,Kind::Unknown)||matches!(wanted,Kind::Unknown){return Ok(());}
    match(found,wanted){
        (Kind::Tensor{dtype:a,shape:x,device:d},Kind::Tensor{dtype:b,shape:y,device:e})=>{
            ensure!(a==b,"Slot {name}: expected {b:?}, got {a:?}");
            // Graph inputs may consume device values. Host operators may not.
            ensure!(!*d||*e,"Slot {name}: host operation cannot read device-only tensor");
            if let(Some(x),Some(y))=(x,y){
                ensure!(x.len()==y.len()&&x.iter().zip(y).all(|(&a,&b)|a==0||b==0||a==b),"Slot {name}: incompatible shapes {x:?} and {y:?}");
            }
        }
        _=>ensure!(found==wanted,"Slot {name}: expected {wanted:?}, got {found:?}"),
    }
    Ok(())
}
fn cpu(s:&State,name:&str,types:&[DType])->Result<()>{
    match read(s,name)?{
        Kind::Unknown=>Ok(()),
        Kind::Tensor{dtype,device:false,..} if types.is_empty()||types.contains(dtype)=>Ok(()),
        other=>bail!("Slot {name}: unsupported host tensor type {other:?}"),
    }
}
fn graph(s:&mut State,sessions:&BTreeMap<String,Session>,model:&str,inputs:&BTreeMap<String,String>,outputs:&BTreeMap<String,(String,bool)>)->Result<()>{
    let session=sessions.get(model).context("Unknown model")?;
    for i in session.inputs(){
        let (dtype,shape)=tensor_signature(i.dtype())?;
        let source=inputs.get(i.name()).context("Missing graph input binding")?;
        expect(s,source,&Kind::Tensor{dtype,shape:Some(shape),device:true})?;
    }
    for o in session.outputs(){
        if let Some((slot,device))=outputs.get(o.name()){
            let (dtype,shape)=tensor_signature(o.dtype())?;
            s.insert(slot.clone(),Kind::Tensor{dtype,shape:Some(shape),device:*device});
        }
    }
    Ok(())
}
fn join(a:&State,b:&State)->State{
    a.iter().filter_map(|(name,x)|b.get(name).map(|y|{
        let k=if x==y{x.clone()}else if let(Kind::Tensor{dtype:d,device:p,..},Kind::Tensor{dtype:e,device:q,..})=(x,y){
            if d==e&&p==q{Kind::Tensor{dtype:*d,shape:None,device:*p}}else{Kind::Unknown}
        }else{Kind::Unknown};
        (name.clone(),k)
    })).collect()
}
pub fn check(recipe:&Recipe,sessions:&BTreeMap<String,Session>)->Result<()>{
    let mut state=recipe.inputs.iter().map(|(name,i)|(name.clone(),kind(i.dtype,i.shape.clone()))).collect();
    steps(&recipe.pipeline,sessions,&mut state)?;
    for source in recipe.outputs.values(){
        ensure!(!matches!(read(&state,source)?,Kind::Bytes|Kind::Messages|Kind::Tensor{device:true,..}),"Output {source} needs explicit decoding or CPU placement");
    }
    Ok(())
}
fn steps(steps_list:&[Step],sessions:&BTreeMap<String,Session>,s:&mut State)->Result<()>{
    let f32kind=||tensor(DType::Float32,None);
    let int=||tensor(DType::Int64,None);
    let float_types=[DType::Float32,DType::Float16,DType::Bfloat16];
    for (idx,step) in steps_list.iter().enumerate(){
        (||->Result<()>{
        match step{
            Step::Constant{output,dtype,shape,..}=>{s.insert(output.clone(),kind(*dtype,shape.clone()));}
            Step::Fill{output,dtype,shape,..}=>{s.insert(output.clone(),kind(*dtype,Some(shape.clone())));}
            Step::Noise{output,shape}=>{s.insert(output.clone(),tensor(DType::Float32,Some(shape.clone())));}
            Step::Copy{source,output}|Step::Alias{source,output}=>{let k=read(s,source)?.clone();s.insert(output.clone(),k);}
            Step::Drop{source}=>{s.remove(source);}
            Step::Emit{source,..}=>{ensure!(!matches!(read(s,source)?,Kind::Bytes|Kind::Messages|Kind::Tensor{device:true,..}),"Emit needs exportable value");}
            Step::Infer{model,inputs,outputs}=>graph(s,sessions,model,inputs,&outputs.iter().map(|(k,v)|(k.clone(),(v.clone(),false))).collect())?,
            Step::BoundInfer{model,inputs,outputs}=>graph(s,sessions,model,inputs,&outputs.iter().map(|(k,v)|(k.clone(),(v.slot.clone(),matches!(v.device,crate::recipe::OutputDevice::Cuda)))).collect())?,
            Step::Parallel{graphs}=>{
                let original=s.clone();
                for g in graphs{
                    let mut local=original.clone();
                    graph(&mut local,sessions,&g.model,&g.inputs,&g.outputs.iter().map(|(k,v)|(k.clone(),(v.clone(),false))).collect())?;
                    for dest in g.outputs.values(){s.insert(dest.clone(),local.remove(dest).context("Missing parallel output")?);}
                }
            }
            Step::Transform{source,output,..}|Step::PadOrTrim{source,output,..}|Step::Stft{source,output,..}|Step::Mel{source,output,..}|Step::LogMel{source,output,..}=>{
                expect(s,source,&f32kind())?;s.insert(output.clone(),f32kind());
            }
            Step::IntBinary{left,right,output,..}|Step::Compare{left,right,output,..}=>{
                expect(s,left,&int())?;expect(s,right,&int())?;s.insert(output.clone(),int());
            }
            Step::Range{start,stop,output,..}=>{
                expect(s,start,&int())?;expect(s,stop,&int())?;s.insert(output.clone(),tensor(DType::Int64,Some(vec![0])));
            }
            Step::Gather{source,indices,output,..}|Step::ReshapeFrom{source,shape:indices,output}=>{
                cpu(s,source,&[])?;expect(s,indices,&int())?;
                let k=match read(s,source)?{Kind::Tensor{dtype,..}=>tensor(*dtype,None),_=>Kind::Unknown};
                s.insert(output.clone(),k);
            }
            Step::FillFrom{shape,output,dtype,..}=>{
                expect(s,shape,&tensor(DType::Int64,Some(vec![0])))?;
                ensure!(!matches!(dtype,DType::String|DType::Bytes|DType::Messages),"Fill requires numeric dtype");
                s.insert(output.clone(),tensor(*dtype,None));
            }
            Step::DdimFrom{sample,prediction,output,alpha,previous_alpha,..}=>{
                for src in [sample,prediction,alpha,previous_alpha]{expect(s,src,&f32kind())?;}
                s.insert(output.clone(),f32kind());
            }
            Step::Matmul{left,right,output}=>{
                expect(s,left,&tensor(DType::Float32,Some(vec![0,0])))?;
                expect(s,right,&tensor(DType::Float32,Some(vec![0,0])))?;
                s.insert(output.clone(),tensor(DType::Float32,Some(vec![0,0])));
            }
            Step::Binary{left,right,output,..}=>{
                expect(s,left,&f32kind())?;expect(s,right,&f32kind())?;s.insert(output.clone(),f32kind());
            }
            Step::Guidance{unconditioned,conditioned,output,..}=>{
                expect(s,unconditioned,&f32kind())?;expect(s,conditioned,&f32kind())?;s.insert(output.clone(),f32kind());
            }
            Step::Ddim{sample,prediction,output,..}=>{
                expect(s,sample,&f32kind())?;expect(s,prediction,&f32kind())?;s.insert(output.clone(),f32kind());
            }
            Step::MaskedMean{source,mask,output}=>{
                expect(s,source,&tensor(DType::Float32,Some(vec![0,0,0])))?;
                expect(s,mask,&tensor(DType::Int64,Some(vec![0,0])))?;
                s.insert(output.clone(),tensor(DType::Float32,Some(vec![0,0])));
            }
            Step::Cast{source,output,dtype}=>{
                cpu(s,source,&[])?;
                ensure!(!matches!(dtype,DType::Bytes|DType::String|DType::Messages),"Cast target must be numeric");
                let shape=if let Kind::Tensor{shape,..}=read(s,source)?{shape.clone()}else{None};
                s.insert(output.clone(),kind(*dtype,shape));
            }
            Step::Reshape{source,output,shape}=>{
                cpu(s,source,&[])?;
                let k=match read(s,source)?{
                    Kind::Tensor{dtype,..}=>tensor(*dtype,Some(shape.clone())),_=>Kind::Unknown
                };
                s.insert(output.clone(),k);
            }
            Step::Slice{source,output,..}=>{
                cpu(s,source,&[DType::Float32,DType::Float16,DType::Bfloat16,DType::Int64])?;
                let k=match read(s,source)?{Kind::Tensor{dtype,..}=>tensor(*dtype,None),_=>Kind::Unknown};
                s.insert(output.clone(),k);
            }
            Step::ShapeOf{source,output}=>{
                ensure!(matches!(read(s,source)?,Kind::Tensor{..}|Kind::Unknown),"shape_of requires tensor");
                s.insert(output.clone(),tensor(DType::Int64,Some(vec![0])));
            }
            Step::Concat{sources,output,..}=>{
                let mut dtype=None;
                for src in sources{
                    cpu(s,src,&[DType::Float32,DType::Int64])?;
                    if let Kind::Tensor{dtype:d,..}=read(s,src)?{ensure!(dtype.is_none_or(|x|x==*d),"Mixed concat dtypes");dtype=Some(*d);}
                }
                s.insert(output.clone(),dtype.map(|d|tensor(d,None)).unwrap_or(Kind::Unknown));
            }
            Step::ImageDecode{source,output,..}|Step::ImageProcessor{source,output,..}|Step::AudioDecode{source,output,..}=>{
                expect(s,source,&Kind::Bytes)?;s.insert(output.clone(),f32kind());
            }
            Step::ImageEncode{source,output,..}|Step::AudioEncode{source,output,..}=>{
                expect(s,source,&f32kind())?;s.insert(output.clone(),Kind::Json);
            }
            Step::FormatChat{source,output,..}=>{expect(s,source,&Kind::Messages)?;s.insert(output.clone(),Kind::Text);}
            Step::Tokenize{source,pair,output,mask,token_type_ids,max_length,pad_to_max,..}=>{
                expect(s,source,&Kind::Text)?;if let Some(p)=pair{expect(s,p,&Kind::Text)?;}
                let k=tensor(DType::Int64,Some(vec![1,if *pad_to_max{*max_length}else{0}]));
                s.insert(output.clone(),k.clone());s.insert(mask.clone(),k.clone());if let Some(t)=token_type_ids{s.insert(t.clone(),k);}
            }
            Step::Decode{source,output,..}=>{expect(s,source,&int())?;s.insert(output.clone(),Kind::Text);}
            Step::Sample{source,output,..}=>{cpu(s,source,&float_types)?;s.insert(output.clone(),tensor(DType::Int64,Some(vec![1,1])));}
            Step::Classify{source,output,..}=>{cpu(s,source,&float_types)?;s.insert(output.clone(),Kind::Json);}
            Step::SequenceMeta{mask,attention,position}=>{
                expect(s,mask,&tensor(DType::Int64,Some(vec![1,0])))?;
                s.insert(attention.clone(),tensor(DType::Int64,Some(vec![1,0])));
                s.insert(position.clone(),tensor(DType::Int64,Some(vec![1,1])));
            }
            Step::Nms{boxes,scores,output,..}=>{
                expect(s,boxes,&tensor(DType::Float32,Some(vec![0,4])))?;expect(s,scores,&tensor(DType::Float32,Some(vec![0])))?;
                s.insert(output.clone(),tensor(DType::Int64,Some(vec![0])));
            }
            Step::Generate{model,token_input,initial_token,logits,cache,inputs,attention,position,output,..}=>{
                expect(s,initial_token,&int())?;
                let session=&sessions[model];
                for i in session.inputs(){
                    let (dtype,shape)=tensor_signature(i.dtype())?;
                    let name=i.name();
                    let wanted=Kind::Tensor{dtype,shape:Some(shape),device:true};
                    if name==token_input{ensure!(dtype==DType::Int64,"Decoder token input must be int64");}
                    else if let Some(c)=cache.get(name){
                        expect(s,&c.initial,&wanted)?;
                        let o=session.outputs().iter().find(|o|o.name()==c.present).context("Missing present cache")?;
                        let (present_dtype,_)=tensor_signature(o.dtype())?;
                        ensure!(present_dtype==dtype,"Cache {name} dtype changes across steps");
                    }else if let Some(src)=inputs.get(name){expect(s,src,&wanted)?;}
                    else if let Some(a)=attention.as_ref().filter(|a|a.input==name){expect(s,&a.initial,&int())?;ensure!(dtype==DType::Int64,"Attention input must be int64");}
                    else if let Some(p)=position.as_ref().filter(|p|p.input==name){expect(s,&p.start,&int())?;ensure!(dtype==DType::Int64,"Position input must be int64");}
                }
                let o=session.outputs().iter().find(|o|o.name()==logits).context("Missing logits")?;
                let (dtype,_)=tensor_signature(o.dtype())?;
                ensure!(float_types.contains(&dtype),"Unsupported decoder logits dtype");
                s.insert(output.clone(),tensor(DType::Int64,Some(vec![1,0])));
            }
            Step::If{condition,then,otherwise}=>{
                expect(s,&condition.source,&int())?;
                let mut a=s.clone();let mut b=s.clone();
                steps(then,sessions,&mut a)?;steps(otherwise,sessions,&mut b)?;*s=join(&a,&b);
            }
            Step::Repeat{count,steps:body,until,index}=>{
                let mut a=s.clone();if let Some(i)=index{a.insert(i.clone(),tensor(DType::Int64,Some(vec![])));}steps(body,sessions,&mut a)?;
                if let Some(c)=until{expect(&a,&c.source,&int())?;}
                if *count>1{let mut b=a.clone();if let Some(i)=index{b.insert(i.clone(),tensor(DType::Int64,Some(vec![])));}steps(body,sessions,&mut b)?;a=join(&a,&b);}
                *s=a;
            }
        }
        Ok(())})().with_context(||format!("Static type check at step {}",idx+1))?;
    }
    Ok(())
}
