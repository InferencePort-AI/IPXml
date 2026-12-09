//! Supported HF image processor configuration subset. Unsupported modes fail
//! explicitly; PIL interpolation parity is not assumed.
use anyhow::{Result,Context,ensure,bail};
use serde_json::Value;
use ndarray::{ArrayD,IxDyn};
use image::{GenericImageView,imageops::FilterType};
use std::io::Cursor;

pub struct ImageProcessor {
    resize:Option<Size>,crop:Option<(u32,u32)>,filter:FilterType,
    scale:f32,mean:[f32;3],std:[f32;3],
}
enum Size{Fixed(u32,u32),Shortest(u32)}
fn dim(v:&Value)->Result<u32>{
    let n=u32::try_from(v.as_u64().context("Expected image dimension")?)?;
    ensure!((1..=8192).contains(&n),"Image dimension exceeds limit");Ok(n)
}
fn pair(v:&Value)->Result<(u32,u32)>{
    if v.is_u64(){let d=dim(v)?;return Ok((d,d));}
    Ok((dim(&v["width"])?,dim(&v["height"])?))
}
fn triple(v:&Value)->Result<[f32;3]>{
    let a=v.as_array().context("Expected RGB normalization array")?;
    ensure!(a.len()==3,"RGB normalization requires 3 channels");
    let mut out=[0.;3];for (i,x) in a.iter().enumerate(){out[i]=x.as_f64().context("Invalid normalization number")? as f32;}
    ensure!(out.iter().all(|v|v.is_finite()),"Non-finite normalization");Ok(out)
}
impl ImageProcessor{
    pub fn load(raw:&str)->Result<Self>{
        let v:Value=serde_json::from_str(raw)?;
        let kind=v["image_processor_type"].as_str().or_else(||v["feature_extractor_type"].as_str()).context("Missing image processor type")?;
        ensure!(matches!(kind,"ViTImageProcessor"|"ViTFeatureExtractor"|"CLIPImageProcessor"|"CLIPFeatureExtractor"|"DeiTImageProcessor"),"Unsupported image processor family");
        for key in ["do_pad","do_thumbnail","do_reduce_labels","do_flip_channel_order"]{ensure!(v[key].as_bool()!=Some(true),"Unsupported processor option {key}");}
        ensure!(v["do_convert_rgb"].as_bool()!=Some(false),"Only RGB conversion is supported");
        let resize=if v["do_resize"].as_bool().unwrap_or(true){
            let size=&v["size"];
            if let Some(n)=size.get("shortest_edge"){ensure!(size.as_object().is_some_and(|o|o.len()==1),"Unsupported shortest-edge resize options");Some(Size::Shortest(dim(n)?))}
            else{let (w,h)=pair(size)?;Some(Size::Fixed(w,h))}
        }else{None};
        let crop=if v["do_center_crop"].as_bool().unwrap_or(false){Some(pair(&v["crop_size"])?)}else{None};
        let filter=match v["resample"].as_u64().unwrap_or(2){0=>FilterType::Nearest,2=>FilterType::Triangle,3=>FilterType::CatmullRom,1=>FilterType::Lanczos3,_=>bail!("Unsupported resize filter")};
        let scale=if v["do_rescale"].as_bool().unwrap_or(true){v["rescale_factor"].as_f64().unwrap_or(1./255.) as f32}else{1.};
        ensure!(scale.is_finite(),"Invalid scale");
        let (mean,std)=if v["do_normalize"].as_bool().unwrap_or(true){(triple(&v["image_mean"])?,triple(&v["image_std"])?)}else{([0.;3],[1.;3])};
        ensure!(std.iter().all(|v|*v>0.),"Invalid normalization standard deviation");
        Ok(Self{resize,crop,filter,scale,mean,std})
    }
    pub fn process(&self,bytes:&[u8])->Result<ArrayD<f32>>{
        let mut reader=image::io::Reader::new(Cursor::new(bytes)).with_guessed_format()?;
        let mut limits=image::io::Limits::default();limits.max_image_width=Some(8192);limits.max_image_height=Some(8192);limits.max_alloc=Some(64*1024*1024);reader.limits(limits);
        let mut img=reader.decode()?;
        if let Some(size)=&self.resize {
            let (w,h)=img.dimensions();
            let (tw,th)=match *size{
                Size::Fixed(w,h)=>(w,h),
                Size::Shortest(d)=>if w<=h{(d,u32::try_from(h as u64*d as u64/w as u64)?)}else{(u32::try_from(w as u64*d as u64/h as u64)?,d)},
            };
            ensure!(tw<=8192&&th<=8192,"Resized image exceeds dimension limit");
            crate::bounded_elements(&[tw as usize,th as usize,3])?;
            img=img.resize_exact(tw,th,self.filter);
        }
        if let Some((w,h))=self.crop{
            let (iw,ih)=img.dimensions();
            ensure!(iw>=w&&ih>=h,"Center crop would need unsupported padding");
            img=img.crop_imm((iw-w)/2,(ih-h)/2,w,h);
        }
        let rgb=img.to_rgb8();let(w,h)=rgb.dimensions();
        crate::bounded_elements(&[3,h as usize,w as usize])?;
        let mut out=ArrayD::zeros(IxDyn(&[1,3,h as usize,w as usize]));
        for (x,y,p) in rgb.enumerate_pixels(){for c in 0..3 {out[[0,c,y as usize,x as usize]]=(p[c] as f32*self.scale-self.mean[c])/self.std[c];}}
        Ok(out)
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn processor_preserves_rgb_and_normalizes(){
        let config=r#"{"image_processor_type":"ViTImageProcessor","size":{"height":1,"width":1},"do_normalize":true,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"rescale_factor":0.00392156862745,"resample":0}"#;
        let p=ImageProcessor::load(config).unwrap();
        let img=image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(1,1,image::Rgb([255,0,255])));
        let mut bytes=Cursor::new(Vec::new());img.write_to(&mut bytes,image::ImageOutputFormat::Png).unwrap();
        let out=p.process(bytes.get_ref()).unwrap();
        assert_eq!(out.shape(),&[1,3,1,1]);assert_eq!(out.iter().copied().collect::<Vec<_>>(),vec![1.,-1.,1.]);
    }
}
