//! Continuous CPU decoder scheduler primitives. Each active sequence owns
//! its token/cache state, RNG, EOS handling and deadline. Batch only identical
//! graph input signatures; never pad or reinterpret incompatible caches.
use super::*;
use std::sync::{Arc,atomic::AtomicBool};

#[derive(Clone)]
struct Config {
    model:String,token_input:String,initial_token:String,logits:String,
    cache:BTreeMap<String,CacheBinding>, inputs:BTreeMap<String,String>,
    attention:Option<AttentionBinding>,position:Option<PositionBinding>,
    max_new_tokens:usize,eos:Vec<i64>,output:String,
    temperature:f32,top_k:Option<usize>,top_p:Option<f32>,
}
fn config(r:&Recipe)->Result<Config>{
    ensure!(r.advanced && !r.batchable && r.models.len()==1 && r.pipeline.len()==1 && r.outputs.len()==1,"Continuous batching requires advanced mode, one decoder operation and one output");
    let Step::Generate{model,token_input,initial_token,logits,cache,inputs,attention,position,max_new_tokens,eos,output,temperature,top_k,top_p,emit}=&r.pipeline[0] else{bail!("Continuous recipe must contain only generate")};
    ensure!(emit.is_none()&&r.outputs.values().all(|v|v==output),"Continuous mode returns final tokens; emit is unsupported");
    let g=r.models.get(model).context("Missing decoder")?;
    ensure!(g.execution.as_ref().and_then(|e|e.provider).is_none_or(|p|matches!(p,Provider::Cpu)),"Continuous batching is CPU-only in this preview");
    let mut sources=vec![initial_token.as_str()];
    sources.extend(cache.values().map(|c|c.initial.as_str()));
    sources.extend(inputs.values().map(String::as_str));
    if let Some(a)=attention{sources.push(&a.initial);}
    if let Some(p)=position{sources.push(&p.start);}
    ensure!(sources.iter().all(|s|r.inputs.contains_key(*s)),"Initial decoder/cache values must be declared recipe inputs");
    ensure!(r.inputs.values().all(|i|!matches!(i.dtype,DType::String|DType::Bytes|DType::Messages)),"Continuous inputs must be numeric");
    Ok(Config{model:model.clone(),token_input:token_input.clone(),initial_token:initial_token.clone(),logits:logits.clone(),cache:cache.clone(),inputs:inputs.clone(),attention:attention.clone(),position:position.clone(),max_new_tokens:*max_new_tokens,eos:eos.clone(),output:output.clone(),temperature:*temperature,top_k:*top_k,top_p:*top_p})
}
pub(super) fn validate(r:&Recipe)->Result<()>{config(r).map(|_|())}

pub struct Sequence {
    values:BTreeMap<String,Slot>,
    generated:Vec<i64>,
    rng:StdRng,
    deadline:Instant,
    started:Instant,
    finished:bool,
    batch_sizes:Vec<usize>,
}
impl Sequence {
    pub fn expired(&self)->bool{Instant::now()>=self.deadline}
    pub fn finished(&self)->bool{self.finished}
    pub fn signature(&self)->String{
        self.values.iter().map(|(name,v)|format!("{name}:{:?}",v.tensor().map(|t|t.dtype()))).collect::<Vec<_>>().join("|")
    }
    pub fn bytes(&self)->Result<usize>{
        self.values.values().try_fold(0usize,|a,v|a.checked_add(v.bytes()?).context("Sequence byte overflow"))
    }
}

pub struct Decoder {
    runner:RecipeRunner,
    cfg:Config,
}
impl Decoder {
    pub fn new(runner:RecipeRunner)->Result<Self>{
        ensure!(runner.recipe.continuous_batchable,"Recipe did not opt into continuous batching");
        let cfg=config(&runner.recipe)?;
        let session=&runner.sessions[&cfg.model];
        // All requested graph tensors must explicitly support dynamic batch.
        for outlet in session.inputs().iter().chain(session.outputs().iter()){
            let ort::value::ValueType::Tensor{shape,..}=outlet.dtype() else{bail!("Continuous graph must use dense tensors")};
            ensure!(!shape.is_empty()&&shape[0]==-1,"Continuous graph requires dynamic axis zero");
        }
        Ok(Self{runner,cfg})
    }
    pub fn start(&self,raw:&Value,seed:u64)->Result<Sequence>{
        let raw=raw.as_object().context("Expected JSON object")?;
        ensure!(raw.len()==self.runner.recipe.inputs.len(),"Incorrect input count");
        let mut state=HashMap::new();
        for (name,input) in &self.runner.recipe.inputs{
            put(&mut state,name,make_tensor(input.dtype,raw.get(name).context("Missing sequence input")?,input.shape.as_deref())?,self.runner.recipe.limits.state_bytes)?;
        }
        let mut values=BTreeMap::new();
        let id=int_scalar(get(&state,&self.cfg.initial_token)?)?;
        values.insert(self.cfg.token_input.clone(),int_tensor(vec![1,1],vec![id])?);
        for (name,src) in &self.cfg.inputs{values.insert(name.clone(),alias(get(&state,src)?)?);}
        for (name,binding) in &self.cfg.cache{values.insert(name.clone(),alias(get(&state,&binding.initial)?)?);}
        if let Some(a)=&self.cfg.attention{
            let (shape,data)=get(&state,&a.initial)?.cpu_tensor()?.try_extract_tensor::<i64>()?;
            ensure!(shape.len()==2&&shape[0]==1&&data.len()<=32768&&data.iter().all(|v|*v==0||*v==1),"Invalid attention mask");
            values.insert(a.input.clone(),int_tensor(vec![1,data.len()],data.to_vec())?);
        }
        if let Some(p)=&self.cfg.position{
            values.insert(p.input.clone(),int_tensor(vec![1,1],vec![int_scalar(get(&state,&p.start)?)?])?);
        }
        for value in values.values(){
            let ort::value::ValueType::Tensor{shape,..}=value.cpu_tensor()?.dtype() else{bail!("Expected dense tensor")};
            ensure!(!shape.is_empty()&&shape[0]==1&&dims(shape)?<=crate::MAX_TENSOR_ELEMENTS,"Each sequence needs a CPU tensor with leading dimension one");
        }
        let now=Instant::now();
        let seq=Sequence{values,generated:Vec::new(),rng:StdRng::seed_from_u64(seed),deadline:now+Duration::from_millis(self.runner.recipe.limits.timeout_ms),started:now,finished:false,batch_sizes:Vec::new()};
        ensure!(seq.bytes()?<=self.runner.recipe.limits.state_bytes,"Sequence state budget");
        Ok(seq)
    }
    pub fn step(&mut self,sequences:&mut [&mut Sequence])->Result<()>{
        let n=sequences.len();
        ensure!((1..=32).contains(&n),"Invalid decoder batch");
        let key=sequences[0].signature();
        ensure!(sequences.iter().all(|s|!s.finished&&!s.expired()&&s.signature()==key),"Incompatible or expired sequence");
        let mut args=Vec::new();
        for name in sequences[0].values.keys(){
            let slots=sequences.iter().map(|seq|seq.values.get(name).context("Missing input slot")).collect::<Result<Vec<_>>>()?;
            args.push((name.clone(),stack(&slots)?));
        }
        let deadline=sequences.iter().map(|seq|seq.deadline).min().context("Empty batch")?;
        let watchdog=Deadline::new(deadline,Arc::new(AtomicBool::new(false)))?;
        let session=self.runner.sessions.get_mut(&self.cfg.model).context("Missing decoder")?;
        let mut output=session.run_with_options(args.iter().map(|(n,v)|Ok((n.as_str(),v.cpu_tensor()?))).collect::<Result<Vec<_>>>()?,&*watchdog.options)?;
        let logits=output.remove(self.cfg.logits.as_str()).context("Missing logits")?;
        let (shape,data)=logits.try_extract_tensor::<f32>().context("Continuous mode requires float32 logits")?;
        ensure!((shape.len()==2||shape.len()==3)&&shape[0]==n as i64&&data.len()%n==0,"Unexpected batched logits shape");
        let vocab=usize::try_from(*shape.last().context("Missing vocabulary")?)?;
        let stride=data.len()/n;
        ensure!(vocab>0&&vocab<=1_000_000&&stride>=vocab,"Invalid vocabulary");
        let mut next=Vec::with_capacity(n);
        for (i,seq) in sequences.iter_mut().enumerate(){
            let lane=&data[(i+1)*stride-vocab..(i+1)*stride];
            next.push(sample(lane,self.cfg.temperature,self.cfg.top_k,self.cfg.top_p,&mut seq.rng)? as i64);
        }
        let mut updates=BTreeMap::new();
        for (name,c) in &self.cfg.cache{
            let value=output.remove(c.present.as_str()).context("Missing present cache")?;
            updates.insert(name.clone(),split(&value,n)?);
        }
        drop(output);
        for (i,seq) in sequences.iter_mut().enumerate(){
            seq.generated.push(next[i]);seq.batch_sizes.push(n);
            seq.finished=seq.generated.len()>=self.cfg.max_new_tokens||self.cfg.eos.contains(&next[i]);
            if seq.finished{seq.values.clear();continue;}
            seq.values.insert(self.cfg.token_input.clone(),int_tensor(vec![1,1],vec![next[i]])?);
            if let Some(a)=&self.cfg.attention{
                let (_,data)=seq.values[&a.input].cpu_tensor()?.try_extract_tensor::<i64>()?;
                ensure!(data.len()<32768,"Attention mask limit");
                let mut mask=data.to_vec();mask.push(1);
                seq.values.insert(a.input.clone(),int_tensor(vec![1,mask.len()],mask)?);
            }
            if let Some(p)=&self.cfg.position{
                let id=int_scalar(&seq.values[&p.input])?.checked_add(1).context("Position overflow")?;
                seq.values.insert(p.input.clone(),int_tensor(vec![1,1],vec![id])?);
            }
        }
        for (name,values) in updates{
            for (seq,slot) in sequences.iter_mut().zip(values){if !seq.finished{seq.values.insert(name.clone(),slot);}}
        }
        for seq in sequences.iter(){
            ensure!(seq.bytes()?<=self.runner.recipe.limits.state_bytes,"Sequence cache budget exceeded");
        }
        Ok(())
    }
    pub fn finish(&self,seq:Sequence)->Result<Value>{
        ensure!(seq.finished,"Sequence is not complete");
        let name=self.runner.recipe.outputs.keys().next().context("Missing output")?;
        let mut outputs=serde_json::Map::new();
        outputs.insert(name.clone(),json!({"dtype":"int64","shape":[1,seq.generated.len()],"data":seq.generated}));
        Ok(json!({"outputs":outputs,"timing":{"total_ms":seq.started.elapsed().as_secs_f64()*1000.,"decode_batch_sizes":seq.batch_sizes}}))
    }
}
fn alias(s:&Slot)->Result<Slot>{
    match s{Slot::Tensor(v)=>Ok(Slot::Tensor(v.clone())),_=>bail!("Continuous mode requires CPU tensors")}
}
fn int_tensor(shape:Vec<usize>,data:Vec<i64>)->Result<Slot>{
    Ok(Slot::native(Tensor::from_array((shape,data))?.into_dyn()))
}

// Host gather/scatter keeps exact cache types; no JSON/float32 round-trip.
// CPU materialization is deliberately bounded. A GPU-resident paged cache
// scheduler would replace these routines rather than silently copy GPU memory.
fn stack(values:&[&Slot])->Result<Slot>{
    let first=values[0].cpu_tensor()?;
    let ort::value::ValueType::Tensor{shape,..}=first.dtype()else{bail!("Expected dense tensor")};
    let per=dims(shape)?;
    ensure!(!shape.is_empty()&&shape[0]==1&&per.checked_mul(values.len()).is_some_and(|x|x<=crate::MAX_TENSOR_ELEMENTS),"Batch tensor element limit");
    let mut shape_out=shape.iter().map(|&v|v as usize).collect::<Vec<_>>();
    shape_out[0]=values.len();
    macro_rules! typed{($ty:ty)=>{{
        let mut data=Vec::<$ty>::with_capacity(per*values.len());
        for value in values{
            let(s,src)=value.cpu_tensor()?.try_extract_tensor::<$ty>()?;
            ensure!(s==shape&&src.len()==per,"Incompatible cache shape");
            data.extend_from_slice(src);
        }
        return Ok(Slot::native(Tensor::from_array((shape_out,data))?.into_dyn()));
    }}}
    macro_rules! check{($ty:ty)=>{if first.try_extract_tensor::<$ty>().is_ok(){typed!($ty);}}}
    check!(f32);check!(f64);check!(half::f16);check!(half::bf16);check!(i64);check!(i32);check!(i8);check!(u8);check!(bool);
    bail!("Unsupported continuous input type")
}
fn split(value:&DynValue,n:usize)->Result<Vec<Slot>>{
    let ort::value::ValueType::Tensor{shape,..}=value.dtype()else{bail!("Expected dense cache")};
    let total=dims(shape)?;
    ensure!(!shape.is_empty()&&shape[0]==n as i64&&total<=crate::MAX_TENSOR_ELEMENTS&&total%n==0,"Invalid cache batch output");
    let per=total/n;
    let mut shape_out=shape.iter().map(|&v|v as usize).collect::<Vec<_>>();shape_out[0]=1;
    macro_rules! typed{($ty:ty)=>{{
        if let Ok((_,data))=value.try_extract_tensor::<$ty>(){
            let mut out=Vec::with_capacity(n);
            for i in 0..n{out.push(Slot::native(Tensor::from_array((shape_out.clone(),data[i*per..(i+1)*per].to_vec()))?.into_dyn()));}
            return Ok(out);
        }
    }}}
    typed!(f32);typed!(f64);typed!(half::f16);typed!(half::bf16);typed!(i64);typed!(i32);typed!(i8);typed!(u8);typed!(bool);
    bail!("Unsupported continuous cache output type")
}
