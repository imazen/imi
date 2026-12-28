//! Version-independent borrowed reconstruction parameters. Parsing, model
//! selection and record scheduling stay with their owning wire drivers.

use super::*;

#[derive(Clone, Copy)]
pub(in crate::lossy) struct Reconstruction<'a> {
    pub info: &'a ImageInfo,
    pub color: LossyColor,
    pub qybr: super::qybr::QYbrParams,
    pub inv_scale: [f32; 3],
    pub dq: &'a [[f32; 64]; 3],
    pub xfer16: &'a Option<(Vec<f32>, f32)>,
    pub clear_q: bool,
    pub rgba8: bool,
    pub mode: LossyEntropy,
}
