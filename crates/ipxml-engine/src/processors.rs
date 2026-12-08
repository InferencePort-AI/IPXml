//! Native bounded DSP and diffusion primitives. Parameter conventions are
//! explicit: no assumption that every processor uses Whisper/Stable Diffusion.
use anyhow::{Result,ensure};
use ndarray::{ArrayD,IxDyn};
use serde::Deserialize;
use crate::recipe::{ChatFormat,PredictionType};

#[derive(Debug,Clone,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message { pub role:String, pub content:String }
pub fn validate_messages(messages:&[Message])->Result<()> {
    ensure!(!messages.is_empty()&&messages.len()<=256,"Invalid message count");
    let mut bytes=0usize;
    for m in messages {
        ensure!(matches!(m.role.as_str(),"system"|"user"|"assistant"),"Unsupported role");
        bytes=bytes.checked_add(m.content.len()).ok_or_else(||anyhow::anyhow!("Message overflow"))?;
    }
    ensure!(bytes<=1024*1024,"Messages exceed limit");
    Ok(())
}
pub fn format_chat(messages:&[Message],format:ChatFormat,generation_prompt:bool)->Result<String> {
    validate_messages(messages)?;
    let mut out=String::new();
    if matches!(format,ChatFormat::Llama3){out.push_str("<|begin_of_text|>");}
    for m in messages {
        // Do not permit data to introduce structural delimiter tokens.
        ensure!(!["<|im_start|>","<|im_end|>","<|begin_of_text|>","<|end_of_text|>","<|start_header_id|>","<|end_header_id|>","<|eot_id|>"].iter().any(|s|m.content.contains(s)),"Reserved chat delimiter in message");
        match format {
            ChatFormat::Chatml=>out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n",m.role,m.content)),
            ChatFormat::Llama3=>out.push_str(&format!("<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",m.role,m.content)),
        }
    }
    if generation_prompt {out.push_str(match format{ChatFormat::Chatml=>"<|im_start|>assistant\n",ChatFormat::Llama3=>"<|start_header_id|>assistant<|end_header_id|>\n\n"});}
    ensure!(out.len()<=2*1024*1024,"Formatted chat exceeds limit");
    Ok(out)
}

// FFT: iterative radix-2 Cooley-Tukey; mixed-radix path for composite windows.
fn fft(re:&mut[f64],im:&mut[f64]){
    let n=re.len();let mut j=0;
    for i in 1..n {
        let mut bit=n>>1;
        while j&bit!=0 {j^=bit;bit>>=1;}
        j^=bit;
        if i<j {re.swap(i,j);im.swap(i,j);}
    }
    let mut len=2;
    while len<=n {
        let a=-std::f64::consts::TAU/len as f64;
        let (wi,wr)=a.sin_cos();
        for base in (0..n).step_by(len){
            let (mut ur,mut ui)=(1.0,0.0);
            for k in 0..len/2{
                let x=base+k;let y=x+len/2;
                let vr=re[y]*ur-im[y]*ui;let vi=re[y]*ui+im[y]*ur;
                re[y]=re[x]-vr;im[y]=im[x]-vi;re[x]+=vr;im[x]+=vi;
                (ur,ui)=(ur*wr-ui*wi,ur*wi+ui*wr);
            }
        }
        len*=2;
    }
}

// Mixed radix decomposition, with small prime DFT leaves. This supports
// common 400-point speech windows without a quadratic full-window DFT.
fn supported_fft(mut n:usize)->bool{
    for p in [2,3,5,7,11,13,17,19,23,29,31] {while n%p==0 && n>1 {n/=p;}}
    n==1
}
fn mixed_fft(re:&[f64],im:&[f64])->(Vec<f64>,Vec<f64>){
    let n=re.len();
    if n.is_power_of_two(){let mut r=re.to_vec();let mut i=im.to_vec();fft(&mut r,&mut i);return(r,i);}
    let factor=[2,3,5,7,11,13,17,19,23,29,31].into_iter().find(|&p|n%p==0).unwrap_or(n);
    let m=n/factor;
    let parts=(0..factor).map(|j|{
        let r=(0..m).map(|k|re[k*factor+j]).collect::<Vec<_>>();
        let i=(0..m).map(|k|im[k*factor+j]).collect::<Vec<_>>();
        mixed_fft(&r,&i)
    }).collect::<Vec<_>>();
    let mut out_r=vec![0.;n];let mut out_i=vec![0.;n];
    for k in 0..n{
        for (j,(r,i)) in parts.iter().enumerate(){
            let (s,c)=(-std::f64::consts::TAU*(j*k) as f64/n as f64).sin_cos();
            out_r[k]+=r[k%m]*c-i[k%m]*s;out_i[k]+=r[k%m]*s+i[k%m]*c;
        }
    }
    (out_r,out_i)
}

pub fn stft(x:&ArrayD<f32>,n:usize,hop:usize,center:bool)->Result<ArrayD<f32>>{
    ensure!(x.ndim()==1||(x.ndim()==2&&x.shape()[0]==1),"STFT expects mono [samples] or [1,samples]");
    ensure!((16..=4096).contains(&n)&&supported_fft(n)&&hop>0&&hop<=n,"Invalid FFT size/hop");
    let data=x.iter().copied().collect::<Vec<_>>();
    ensure!(!data.is_empty()&&data.iter().all(|v|v.is_finite()),"Invalid waveform");
    let pad=if center {n/2}else{0};
    ensure!(!center||data.len()>pad,"Reflect padding exceeds waveform");
    let len=data.len()+2*pad;ensure!(len>=n,"Waveform shorter than FFT");
    let frames=(len-n)/hop+1;let bins=n/2+1;
    crate::bounded_elements(&[bins,frames])?;
    // Bound total CPU work, not merely output allocation.
    ensure!(frames.checked_mul(n).is_some_and(|v|v<=32*1024*1024),"FFT work limit");
    let window=(0..n).map(|i|0.5-0.5*(std::f64::consts::TAU*i as f64/n as f64).cos()).collect::<Vec<_>>();
    let mut out=ArrayD::zeros(IxDyn(&[bins,frames]));
    let mut re=vec![0.;n];let mut im=vec![0.;n];
    for frame in 0..frames{
        for i in 0..n{
            let raw=(frame*hop+i) as isize-pad as isize;
            let idx=if raw<0 {-raw}else if raw>=data.len() as isize{2*(data.len() as isize-1)-raw}else{raw};
            re[i]=data[idx as usize] as f64*window[i];im[i]=0.;
        }
        if n.is_power_of_two(){fft(&mut re,&mut im);}else{(re,im)=mixed_fft(&re,&im);}
        for b in 0..bins{out[[b,frame]]=(re[b]*re[b]+im[b]*im[b]) as f32;}
    }
    Ok(out)
}
fn hz_to_mel(h:f64,slaney:bool)->f64{
    if !slaney {2595.*(1.+h/700.).log10()}else if h<1000.{h/(200./3.)}else{15.+(h/1000.).ln()/(6.4f64.ln()/27.)}
}
fn mel_to_hz(m:f64,slaney:bool)->f64{
    if !slaney {700.*(10f64.powf(m/2595.)-1.)}else if m<15.{m*(200./3.)}else{1000.*((m-15.)*(6.4f64.ln()/27.)).exp()}
}
pub fn mel(x:&ArrayD<f32>,rate:u32,n:usize,bands:usize,min:f32,max:Option<f32>,slaney:bool)->Result<ArrayD<f32>>{
    ensure!((8000..=192000).contains(&rate)&&(16..=4096).contains(&n)&&supported_fft(n)&&(1..=256).contains(&bands),"Invalid Mel parameters");
    ensure!(x.ndim()==2&&x.shape()[0]==n/2+1&&x.iter().all(|v|v.is_finite()&&*v>=0.),"Mel expects [fft bins,frames] power spectrum");
    let max=max.unwrap_or(rate as f32/2.);
    ensure!(min.is_finite()&&max.is_finite()&&min>=0.&&min<max&&max<=rate as f32/2.,"Invalid Mel frequency range");
    let frames=x.shape()[1];crate::bounded_elements(&[bands,frames])?;
    ensure!(bands.checked_mul(frames).and_then(|v|v.checked_mul(n/2+1)).is_some_and(|v|v<=128*1024*1024),"Mel work limit");
    let lo=hz_to_mel(min as f64,slaney);let hi=hz_to_mel(max as f64,slaney);
    let edges=(0..bands+2).map(|i|mel_to_hz(lo+(hi-lo)*i as f64/(bands+1) as f64,slaney)).collect::<Vec<_>>();
    let mut out=ArrayD::<f32>::zeros(IxDyn(&[bands,frames]));
    for m in 0..bands{
        let (a,b,c)=(edges[m],edges[m+1],edges[m+2]);
        for k in 0..n/2+1{
            let hz=k as f64*rate as f64/n as f64;
            let mut w=((hz-a)/(b-a)).min((c-hz)/(c-b)).max(0.);
            if slaney {w*=2./(c-a);}
            if w>0. {for t in 0..frames{out[[m,t]]+=(w*x[[k,t]] as f64) as f32;}}
        }
    }
    Ok(out)
}
pub fn log_mel(mut x:ArrayD<f32>,floor:f32,range:Option<f32>,whisper:bool)->Result<ArrayD<f32>>{
    ensure!(floor.is_finite()&&floor>0.&&x.iter().all(|v|v.is_finite()&&*v>=0.),"Invalid log Mel input");
    x.mapv_inplace(|v|v.max(floor).log10());
    if let Some(r)=range{
        ensure!(r.is_finite()&&r>=0.,"Invalid dynamic range");
        let max=x.iter().copied().fold(f32::NEG_INFINITY,f32::max);
        x.mapv_inplace(|v|v.max(max-r));
    }
    if whisper{x.mapv_inplace(|v|(v+4.)/4.);}
    Ok(x)
}

// Deterministic DDIM (eta=0), without implicit clipping/thresholding.
pub fn ddim(x:ArrayD<f32>,p:ArrayD<f32>,alpha:f32,prev:f32,kind:PredictionType)->Result<ArrayD<f32>>{
    ensure!(x.shape()==p.shape()&&alpha.is_finite()&&prev.is_finite()&&alpha>0.&&alpha<=prev&&prev<=1.,"Invalid DDIM alpha or shape");
    let a=alpha.sqrt();let b=(1.-alpha).sqrt();
    let (original,epsilon)=match kind{
        PredictionType::Epsilon=>((&x-&(&p*b))/a,p),
        PredictionType::VPrediction=>((&x*a)-(&p*b),(&p*a)+(&x*b)),
        PredictionType::Sample=>{ensure!(b>0.,"Sample prediction needs nonzero noise");(p.clone(),(&x-&(&p*a))/b)},
    };
    Ok(original*prev.sqrt()+epsilon*(1.-prev).sqrt())
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn fft_dc(){
        let mut r=vec![1.;16];let mut i=vec![0.;16];fft(&mut r,&mut i);
        assert!((r[0]-16.).abs()<1e-10);assert!(r[1..].iter().all(|v|v.abs()<1e-10));
    }
    #[test]fn mixed_fft_matches_direct_dft(){
        let n=400;let r=(0..n).map(|i|(i as f64*0.1).sin()).collect::<Vec<_>>();
        let (out_r,out_i)=mixed_fft(&r,&vec![0.;n]);
        for k in 0..n {
            let (mut a,mut b)=(0.,0.);
            for (j,v) in r.iter().enumerate(){let (s,c)=(-std::f64::consts::TAU*(j*k) as f64/n as f64).sin_cos();a+=v*c;b+=v*s;}
            assert!((out_r[k]-a).abs()<1e-8 && (out_i[k]-b).abs()<1e-8);
        }
    }
    #[test]fn stft_mel_zero(){
        let x=ArrayD::zeros(IxDyn(&[1,64]));let s=stft(&x,16,8,false).unwrap();
        assert_eq!(s.shape(),&[9,7]);let m=mel(&s,16000,16,4,0.,None,true).unwrap();
        assert_eq!(m.shape(),&[4,7]);assert!(m.iter().all(|v|*v==0.));
    }
    #[test]fn ddim_identity_alpha(){let x=ndarray::array![1.,2.].into_dyn();let p=ndarray::array![0.1,0.2].into_dyn();
        let y=ddim(x.clone(),p,0.5,0.5,PredictionType::Epsilon).unwrap();
        assert!(x.iter().zip(y.iter()).all(|(a,b)|(a-b).abs()<1e-5));}
}
