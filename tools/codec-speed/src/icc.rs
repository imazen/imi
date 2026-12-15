#![forbid(unsafe_code)]

use std::sync::Arc;
use zenpixels_convert::cms::{CmsBackend, CmsTransform};
use zenpixels_convert::{
    AlphaMode, ColorSpace, MoxCms, PixelFormat, RenderingIntent, SampleLayout,
};

pub fn rgb_to_srgb(
    icc: &[u8],
) -> Result<Arc<dyn CmsTransform>, Box<dyn std::error::Error + Send + Sync>> {
    let color = ColorSpace::from_icc(
        icc.into(),
        AlphaMode::None,
        RenderingIntent::RelativeColorimetric,
    )?;
    let source = PixelFormat::new(SampleLayout::RGB8, color)?;
    Ok(MoxCms.build_transform(&source, &PixelFormat::RGB8_SRGB, None)?)
}
