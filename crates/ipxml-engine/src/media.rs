//! Explicit media adapters and deterministic detection postprocessing.
use anyhow::{Result, ensure, bail};
use ndarray::{ArrayD,IxDyn};
use std::io::Cursor;
use crate::recipe::{ImageLayout,ImageColor,ImageFilter};

pub fn decode_image(bytes: &[u8], width: usize,height: usize,layout: ImageLayout,color: ImageColor,filter: ImageFilter) -> Result<ArrayD<f32>> {
    let channels = match color { ImageColor::Rgb=>3, ImageColor::Grayscale=>1 };
    ensure!(width>0 && height>0 && width<=8192 && height<=8192,"Invalid image target dimensions");
    crate::bounded_elements(&[width,height,channels])?;
    let mut reader = image::io::Reader::new(Cursor::new(bytes)).with_guessed_format()?;
    let mut limits = image::io::Limits::default(); limits.max_image_width=Some(8192); limits.max_image_height=Some(8192); limits.max_alloc=Some(64*1024*1024);
    reader.limits(limits);
    let img = reader.decode()?;
    let filter = match filter { ImageFilter::Nearest=>image::imageops::FilterType::Nearest, ImageFilter::Triangle=>image::imageops::FilterType::Triangle, ImageFilter::CatmullRom=>image::imageops::FilterType::CatmullRom, ImageFilter::Lanczos3=>image::imageops::FilterType::Lanczos3 };
    let img = img.resize_exact(width as u32,height as u32,filter);
    let data: Vec<f32> = match color {
        ImageColor::Rgb => img.into_rgb8().into_raw().into_iter().map(f32::from).collect(),
        ImageColor::Grayscale => img.into_luma8().into_raw().into_iter().map(f32::from).collect(),
    };
    let arr = ndarray::Array4::from_shape_vec((1,height,width,channels),data)?;
    Ok(match layout { ImageLayout::Nhwc=>arr.into_dyn(), ImageLayout::Nchw=>arr.permuted_axes([0,3,1,2]).as_standard_layout().to_owned().into_dyn() })
}

pub fn decode_audio(bytes: &[u8], target_rate: Option<u32>) -> Result<ArrayD<f32>> {
    let mut reader = hound::WavReader::new(Cursor::new(bytes))?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    ensure!((1..=8).contains(&channels) && (8000..=192000).contains(&spec.sample_rate),"Invalid WAV format");
    let rate = target_rate.unwrap_or(spec.sample_rate);
    ensure!((8000..=192000).contains(&rate),"Invalid target sample rate");
    let mut samples = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for v in reader.samples::<f32>() { let v=v?; ensure!(v.is_finite(),"Non-finite audio"); samples.push(v); ensure!(samples.len() <= crate::MAX_TENSOR_ELEMENTS,"Audio sample limit"); }
        }
        hound::SampleFormat::Int => {
            ensure!((1..=32).contains(&spec.bits_per_sample),"Unsupported PCM precision");
            let scale = (1u64 << (spec.bits_per_sample-1)) as f64;
            for v in reader.samples::<i32>() { samples.push((v? as f64/scale) as f32); ensure!(samples.len() <= crate::MAX_TENSOR_ELEMENTS,"Audio sample limit"); }
        }
    }
    ensure!(!samples.is_empty() && samples.len()%channels==0,"Invalid WAV frame count");
    let mono = samples.chunks_exact(channels).map(|frame| frame.iter().map(|&v| v as f64).sum::<f64>() as f32/channels as f32).collect::<Vec<_>>();
    let samples = if rate==spec.sample_rate { mono } else {
        let count = (mono.len() as u64).checked_mul(rate as u64).ok_or_else(|| anyhow::anyhow!("Audio size overflow"))?/spec.sample_rate as u64;
        ensure!(count>0 && count<=crate::MAX_TENSOR_ELEMENTS as u64,"Resampled audio limit");
        (0..count).map(|i| {
            let at = i as f64*spec.sample_rate as f64/rate as f64;
            let lo=(at.floor() as usize).min(mono.len()-1); let hi=(lo+1).min(mono.len()-1); let frac=(at-lo as f64) as f32;
            mono[lo]*(1.0-frac)+mono[hi]*frac
        }).collect()
    };
    Ok(ArrayD::from_shape_vec(IxDyn(&[1,samples.len()]),samples)?)
}

// Single-class XYXY non-max suppression. Different classes should use separate
// calls; return original row indices as exact int64 values.
pub fn nms(boxes: &ArrayD<f32>,scores: &ArrayD<f32>,iou: f32,threshold: f32,max_output: usize) -> Result<Vec<i64>> {
    ensure!(boxes.ndim()==2 && boxes.shape()[1]==4 && scores.ndim()==1 && boxes.shape()[0]==scores.len(),"NMS expects [N,4] boxes and [N] scores");
    ensure!(scores.len()<=4096 && max_output>0 && max_output<=4096 && (0.0..=1.0).contains(&iou) && threshold.is_finite(),"Invalid NMS parameters");
    ensure!(boxes.iter().chain(scores.iter()).all(|v| v.is_finite()),"Non-finite NMS input");
    for i in 0..scores.len() { if boxes[[i,2]]<boxes[[i,0]] || boxes[[i,3]]<boxes[[i,1]] { bail!("Invalid XYXY box"); } }
    let mut ranked: Vec<_>=(0..scores.len()).filter(|&i|scores[[i]]>=threshold).collect();
    ranked.sort_by(|&a,&b|scores[[b]].total_cmp(&scores[[a]]).then(a.cmp(&b)));
    let mut kept=Vec::<usize>::new();
    let area=|i:usize| (boxes[[i,2]] as f64-boxes[[i,0]] as f64)*(boxes[[i,3]] as f64-boxes[[i,1]] as f64);
    for i in ranked {
        let overlaps=kept.iter().any(|&j| {
            let w=(boxes[[i,2]].min(boxes[[j,2]]) as f64-boxes[[i,0]].max(boxes[[j,0]]) as f64).max(0.0);
            let h=(boxes[[i,3]].min(boxes[[j,3]]) as f64-boxes[[i,1]].max(boxes[[j,1]]) as f64).max(0.0);
            let inter=w*h; let union=area(i)+area(j)-inter;
            union>0.0 && inter/union>iou as f64
        });
        if !overlaps { kept.push(i); if kept.len()==max_output { break; } }
    }
    Ok(kept.into_iter().map(|i| i as i64).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn suppresses_duplicate_boxes() {
        let b=ndarray::array![[0.,0.,10.,10.],[0.,0.,10.,10.],[20.,20.,25.,25.]].into_dyn();
        let s=ndarray::array![0.9,0.8,0.7].into_dyn();
        assert_eq!(nms(&b,&s,0.5,0.1,3).unwrap(),vec![0,2]);
    }
}

// Encode a single RGB/grayscale tensor as a bounded PNG response. No output
// path is accepted; generated media stays in memory.
pub fn encode_image(x:&ArrayD<f32>,layout:ImageLayout,color:ImageColor,min:f32,max:f32)->Result<serde_json::Value>{
    use base64::{Engine as _,engine::general_purpose::STANDARD};
    ensure!(min.is_finite()&&max.is_finite()&&max>min&&x.ndim()==4&&x.shape()[0]==1,"Invalid image output shape or range");
    let channels=match color{ImageColor::Rgb=>3,ImageColor::Grayscale=>1};
    let (h,w,c)=match layout{ImageLayout::Nchw=>(x.shape()[2],x.shape()[3],x.shape()[1]),ImageLayout::Nhwc=>(x.shape()[1],x.shape()[2],x.shape()[3])};
    ensure!(c==channels&&h>0&&w>0&&h<=4096&&w<=4096,"Invalid image output dimensions");
    ensure!(h.checked_mul(w).and_then(|n|n.checked_mul(c)).is_some_and(|n|n<=8*1024*1024),"Image output limit");
    let mut raw=Vec::with_capacity(h*w*c);
    for y in 0..h{for px in 0..w{for ch in 0..c{
        let v=match layout{ImageLayout::Nchw=>x[[0,ch,y,px]],ImageLayout::Nhwc=>x[[0,y,px,ch]]};
        ensure!(v.is_finite(),"Non-finite image output");
        raw.push((((v as f64-min as f64)/(max as f64-min as f64)).clamp(0.,1.)*255.).round() as u8);
    }}}
    let img=match color{
        ImageColor::Rgb=>image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(w as u32,h as u32,raw).ok_or_else(||anyhow::anyhow!("Invalid RGB buffer"))?),
        ImageColor::Grayscale=>image::DynamicImage::ImageLuma8(image::GrayImage::from_raw(w as u32,h as u32,raw).ok_or_else(||anyhow::anyhow!("Invalid grayscale buffer"))?),
    };
    let mut out=Cursor::new(Vec::new());img.write_to(&mut out,image::ImageOutputFormat::Png)?;
    ensure!(out.get_ref().len()<=8*1024*1024,"Encoded image limit");
    Ok(serde_json::json!({"media_type":"image/png","width":w,"height":h,"base64":STANDARD.encode(out.into_inner())}))
}
pub fn encode_audio(x:&ArrayD<f32>,rate:u32)->Result<serde_json::Value>{
    use base64::{Engine as _,engine::general_purpose::STANDARD};
    ensure!(x.ndim()==1||(x.ndim()==2&&x.shape()[0]==1),"Audio output must be mono");
    ensure!((8000..=192000).contains(&rate)&&!x.is_empty()&&x.len()<=4_000_000,"Invalid WAV output");
    let mut out=Cursor::new(Vec::new());
    {
        let spec=hound::WavSpec{channels:1,sample_rate:rate,bits_per_sample:16,sample_format:hound::SampleFormat::Int};
        let mut writer=hound::WavWriter::new(&mut out,spec)?;
        for &v in x.iter(){ensure!(v.is_finite(),"Non-finite waveform");writer.write_sample((v.clamp(-1.,1.)*32767.).round() as i16)?;}
        writer.finalize()?;
    }
    Ok(serde_json::json!({"media_type":"audio/wav","sample_rate":rate,"base64":STANDARD.encode(out.into_inner())}))
}

#[cfg(test)]
mod encode_tests{
    use super::*;
    use base64::{Engine as _,engine::general_purpose::STANDARD};
    #[test]fn roundtrip_png(){
        let data=ArrayD::from_shape_vec(IxDyn(&[1,3,1,1]),vec![1.,0.,0.]).unwrap();
        let output=encode_image(&data,ImageLayout::Nchw,ImageColor::Rgb,0.,1.).unwrap();
        let bytes=STANDARD.decode(output["base64"].as_str().unwrap()).unwrap();
        let img=image::load_from_memory(&bytes).unwrap().to_rgb8();
        assert_eq!(img.get_pixel(0,0).0,[255,0,0]);
    }
    #[test]fn roundtrip_wav(){
        let data=ndarray::array![0.,0.5,-0.5].into_dyn();
        let output=encode_audio(&data,16000).unwrap();
        let bytes=STANDARD.decode(output["base64"].as_str().unwrap()).unwrap();
        let x=decode_audio(&bytes,None).unwrap();
        assert!(data.iter().zip(x.iter()).all(|(a,b)|(a-b).abs()<1e-4));
    }
}
