//! Lab-only coefficient bridge for the mapped 4x4 chroma experiment.
//! No normative production decoder changes. RGB8 sRGB only, no alpha/AQ/groups.
use super::*;
/// Existing production zigzag for reversible packing diagnostics.
pub const ZIGZAG8: [u8; 64] = ZIGZAG;

/// Lab pixel and planned scratch budgets, separate from production limits.
pub const MAX_PADDED_PIXELS: usize = 4_194_304;
/// Conservative charge for full-image planes/coefficient copies; not an allocator
/// guarantee. The independent pixel cap bounds allocations even on 32-bit hosts.
pub const MAX_ESTIMATED_WORKING_BYTES: usize = 512 * 1024 * 1024;
const WORKING_BYTES_PER_PADDED_PIXEL: usize = 128;

/// Checked original dimensions, padded dimensions, and padded pixel count.
/// Validate before any pixel allocation or nested coefficient parsing.
pub fn checked_geometry(
    width: usize,
    height: usize,
) -> Result<(u32, u32, usize, usize, usize), Error> {
    let bad = || Error::InvalidInput("chroma lab geometry/working-set cap");
    if width == 0 || height == 0 {
        return Err(bad());
    }
    let w = u32::try_from(width).map_err(|_| bad())?;
    let h = u32::try_from(height).map_err(|_| bad())?;
    let pad = |n: usize| {
        n.checked_add(7)
            .map(|v| v / 8)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(bad)
    };
    let pw = pad(width)?;
    let ph = pad(height)?;
    let pixels = pw.checked_mul(ph).ok_or_else(bad)?;
    let working = pixels
        .checked_mul(WORKING_BYTES_PER_PADDED_PIXEL)
        .ok_or_else(bad)?;
    if pixels > MAX_PADDED_PIXELS || working > MAX_ESTIMATED_WORKING_BYTES {
        return Err(bad());
    }
    Ok((w, h, pw, ph, pixels))
}

fn checked_file_geometry(file: &[u8]) -> Result<(), Error> {
    // Header-only parsing avoids nested DC/AC allocations on oversized files.
    let info = crate::v1::header(file)?.info;
    checked_geometry(info.width as usize, info.height as usize)?;
    Ok(())
}

/// Shared production parameters, including quality clamping (q0 == q1).
pub fn parameters(quality: f32, color: LossyColor) -> ([f32; 3], [[f32; 64]; 3]) {
    let matrix = if color == LossyColor::Xyb { 2 } else { 6 };
    (
        color.default_scales(),
        QParams::from_quality(quality, color, matrix).steps(),
    )
}

/// Production color conversion, right/bottom replication to whole 8x8 blocks.
/// Stride is bytes; only RGB8 sRGB is accepted, alpha is absent.
pub fn planes(
    rgb: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    color: LossyColor,
) -> Result<[Vec<f32>; 3], Error> {
    let (w, h, pw, ph, pixels) = checked_geometry(width, height)?;
    let info = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
    let extent = info
        .checked_stride_len(stride)
        .ok_or(Error::InvalidInput("RGB8 layout"))?;
    if width == 0 || height == 0 || rgb.len() < extent {
        return Err(Error::InvalidInput("RGB8 extent"));
    }
    let mut p: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.0; pixels]);
    for y in 0..ph {
        for x in 0..pw {
            for c in 0..3 {
                let v = rgb[y.min(height - 1) * stride + x.min(width - 1) * 3 + c];
                p[c][y * pw + x] = if color == LossyColor::Xyb {
                    color::SRGB8_TO_LINEAR[v as usize] as f32
                } else {
                    v as f32
                };
            }
        }
    }
    let [a, b, c] = &mut p;
    if color == LossyColor::QYbr {
        qybr::forward_rows(
            qybr::QYbrParams::SRGB,
            255.0,
            color.default_scales(),
            a,
            b,
            c,
        );
    } else {
        enc_simd::color_rows(
            color.default_scales(),
            &color::OPSIN_F32,
            color::OPSIN_BIAS,
            color::CBRT_BIAS,
            a,
            b,
            c,
        );
    }
    Ok(p)
}

/// Canonical 8x8 inverse, raster quantized coefficients and production steps.
pub fn inverse8(q: &[i32], steps: &[f32; 64]) -> [f32; 64] {
    let dq = dct::dequant_factors(steps);
    let mut x = core::array::from_fn(|i| q[i] as f32 * dq[i]);
    dct::idct8x8(&mut x);
    x
}

/// Canonical inverse color and sRGB8 conversion.
pub fn inverse_color(color: LossyColor, p: [f32; 3]) -> [u8; 3] {
    let inv = color.default_scales().map(|v| 1.0 / v);
    match color {
        LossyColor::Xyb => {
            let mut dst = [0u8; 3];
            xyb_power::row_u8(false, &[p[0]; 8], &[p[1]; 8], &[p[2]; 8], inv, &mut dst, 1);
            dst
        }
        LossyColor::QYbr => qybr::inverse_px(qybr::QYbrParams::SRGB, 255.0, inv, p)
            .map(|c| color::rne_pos(c).min(255.0) as u8),
    }
}

/// Entropy-decode a production RGB8 run-level file to exact raster coefficients.
pub fn unpack(file: &[u8]) -> Result<Vec<i32>, Error> {
    checked_file_geometry(file)?;
    v4::inspect_chroma_lab_unpack(file)
}

/// Re-serialize mapped coefficients through production run-level AC and lossless
/// DC coding, complete V4 container. Same q/settings as production444.
/// 4x4 slots live at raster (v*8+u), others zero; its inverse is lab-only.
pub fn pack(
    q: &[i32],
    width: u32,
    height: u32,
    quality: f32,
    color: LossyColor,
) -> Result<Vec<u8>, Error> {
    checked_geometry(width as usize, height as usize)?;
    let g = Geom::new(width, height, 1);
    if width == 0
        || height == 0
        || q.len() != g.bw * g.bh * 192
        || q.iter().any(|&v| v.unsigned_abs() > 4194303)
    {
        return Err(Error::InvalidInput("coefficient extent/range"));
    }
    let cfg = LossyConfig {
        quality,
        color,
        color_explicit: true,
        matrix: if color == LossyColor::Xyb { 2 } else { 6 },
        threads: 6,
        entropy: LossyEntropy::RunLevel,
        column_groups: Some(0),
        stripe_block_rows: 1,
        aq_gamma: 0.0,
        exact_blocks: Some(0.0),
        small_transforms: false,
        adaptive_partitions: false,
        ..Default::default()
    };
    let info = ImageInfo::new(width, height, Channels::Rgb, SampleType::U8);
    encode::encode_lossy_coefs_color(&info, &Metadata::default(), &cfg, q, color, true)
}

/// Actual byte accounting: container, fixed parameters/record framing, AC
/// tables, nested DC head+records, AC lane records. Their sum is complete bytes.
pub fn byte_parts(file: &[u8]) -> Result<[usize; 5], Error> {
    checked_file_geometry(file)?;
    v4::inspect_chroma_lab_byte_parts(file)
}

/// Canonical encoder 8x8 transform, full-resolution plane raster with stride 8.
pub fn forward8(pixels: &[f32; 64]) -> [f32; 64] {
    let mut out = [0.0; 64];
    enc_simd::fdct_row(pixels, 8, 1, &dct::dct_matrix(), &mut out);
    out
}

/// Canonical encoder quantization of one channel, with no adaptive multiplier.
pub fn quantize8(coefs: &[f32; 64], steps: &[f32; 64], round: f32) -> [i32; 64] {
    let mut out = [0; 192];
    enc_simd::quant_row(
        coefs,
        1,
        0,
        &steps.map(|v| 1.0 / v),
        &[],
        round.clamp(0.0, 0.5),
        &mut out,
        &mut [0; 3],
    );
    out[..64].try_into().unwrap()
}

/// Actual color and orthonormal quantizer steps from a bounded RGB8 native
/// run-level image. Restoration experiments must not duplicate these in an
/// outer wrapper where they could disagree with the coded coefficients.
pub fn unpack_parameters(file: &[u8]) -> Result<(LossyColor, [[f32; 64]; 3]), Error> {
    checked_file_geometry(file)?;
    v4::inspect_chroma_lab_parameters(file)
}

#[cfg(all(test, feature = "encode"))]
mod geometry_tests {
    use super::*;
    #[test]
    fn oversized_native_header_rejected_before_nested_parse() {
        let info = ImageInfo::new(16384, 16384, Channels::Rgb, SampleType::U8);
        let mut file = Vec::new();
        crate::container::write_head_v4_features(
            &mut file,
            &info,
            &Metadata::default(),
            crate::Coding::Lossy,
            Some(LossyColor::Xyb),
            crate::DecodeSpeed::Compact,
            crate::parse::header::Features::EMPTY,
        )
        .unwrap();
        crate::container::put_data(&mut file, &[1]);
        assert!(matches!(
            unpack(&file),
            Err(Error::InvalidInput("chroma lab geometry/working-set cap"))
        ));
        assert!(matches!(
            byte_parts(&file),
            Err(Error::InvalidInput("chroma lab geometry/working-set cap"))
        ));
    }
}
