//! Shared byte transforms for Zstd, MinLZ and misa77.
//! The image header supplies channel count and word width. Each entry
//! defines admission, expanded length, reconstruction and forward transform.
//! Wide word predictors (13 and 14) require the extended feature.

use super::{BYTE_PLANES, MIX_PLANES, PACKED_SG_MED, SG_PLANES, SG_PLANES_MED, SG_SUB};
use crate::v4::zstd_filter::rowmix;
use alloc::vec::Vec;

use super::{
    BAD_FAST_LZ, FILTER_BYTE_PLANES_SMART, FILTER_OPAQUE_RGBA_RGB, FILTER_PALETTE,
    FILTER_PALETTE_ROWMIX, FILTER_PGD8, FILTER_PGD16, FILTER_PLANAR_PLAIN, FILTER_PLANAR8,
    FILTER_PLANAR16, FILTER_RAW, FILTER_RAW_PLANES, FILTER_ROWMIX_SG, FILTER_SPAN8_SKIP,
    FILTER_TEMP_SPAN8_DELTA, FILTER_TEMP_SPAN8_UP, FILTER_TEMP_SUB, FILTER_TEMP_SUB_SG_PLANAR,
};
#[cfg(feature = "extended")]
use super::{FILTER_ORDERED_WIDE, FILTER_PLANAR_WIDE};
use crate::{Channels, Error, SampleType};

/// Fallible exact-capacity resize + zero-fill for reusable scratch vectors.
/// Frees undersized capacity before growing so peak allocation never exceeds
/// the admitted buffer bound on small-to-large group transitions.
pub(crate) fn ensure_zeroed<T: Copy>(buf: &mut Vec<T>, len: usize, zero: T) -> Result<(), Error> {
    if buf.capacity() < len {
        *buf = Vec::new();
        buf.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
    }
    buf.clear();
    buf.resize(len, zero);
    Ok(())
}

/// Reusable scratch owned by the inverse byte filters.
#[derive(Default)]
pub(crate) struct FilterScratch {
    pub(crate) prev8: Vec<u8>,
    pub(crate) prev16: Vec<u16>,
    #[cfg(feature = "extended")]
    pub(crate) prev32: Vec<u32>,
    #[cfg(feature = "extended")]
    pub(crate) prev64: Vec<u64>,
}

impl FilterScratch {
    pub(crate) fn retained_bytes(&self) -> usize {
        #[allow(unused_mut)]
        let mut total = self
            .prev8
            .capacity()
            .saturating_add(self.prev16.capacity().saturating_mul(2));
        #[cfg(feature = "extended")]
        {
            total = total
                .saturating_add(self.prev32.capacity().saturating_mul(4))
                .saturating_add(self.prev64.capacity().saturating_mul(8));
        }
        total
    }

    /// Drops scratch owned by other word widths before this filter allocates.
    /// Keeping one live family prevents a reused decoder from exceeding the
    /// row-scratch admission when a stream changes filter width.
    pub(crate) fn select_word_width(&mut self, width: usize) {
        if width != 1 {
            self.prev8 = Vec::new();
        }
        if width != 2 {
            self.prev16 = Vec::new();
        }
        #[cfg(feature = "extended")]
        if width != 4 {
            self.prev32 = Vec::new();
        }
        #[cfg(feature = "extended")]
        if width != 8 {
            self.prev64 = Vec::new();
        }
    }
}

pub(crate) type RawLenFn = fn(usize, usize, Channels, SampleType) -> Option<usize>;
pub(crate) type ExpandedLenFn =
    fn(&[u8], usize, usize, Channels, SampleType) -> Result<usize, Error>;
#[cfg(feature = "encode")]
use how_far::Pulse;

#[cfg(feature = "encode")]
pub(crate) type ForwardFn = fn(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    pulse: &dyn Pulse,
) -> Result<(), Error>;
pub(crate) type InverseFn = fn(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error>;

/// Which `FilterScratch` buffer family an inverse filter uses.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScratchKind {
    None,
    /// Byte-plane ring (`FilterScratch::prev8`), regardless of sample width.
    Bytes,
    /// Sample-word ring (`prev8`, `prev16`, `prev32`, or `prev64` matching `sample.bytes()`).
    SampleWord,
}

/// One registered reversible byte transform.
#[derive(Clone, Copy)]
pub(crate) struct FilterSpec {
    /// Fast-LZ filter byte.
    #[cfg_attr(not(feature = "encode"), allow(dead_code))]
    pub(crate) id: u8,
    /// Whether this filter requires an inter-frame reference (`inter == true`).
    pub(crate) inter_only: bool,
    /// Which `FilterScratch` row buffer this inverse filter uses.
    pub(crate) scratch: ScratchKind,
    /// Exact `Channels` discriminants admitted by this filter, as a bitset.
    pub(crate) channels: u16,
    /// Exact `SampleType` discriminants admitted by this filter, as a bitset.
    pub(crate) samples: u16,
    /// Optional maximum bytes-per-pixel (`0` = unbounded; `4` for `Span8*`).
    pub(crate) max_bpp: u8,
    /// Whether this is a planar per-row predictor filter.
    #[cfg(feature = "encode")]
    pub(crate) planar: bool,
    /// Decompressed byte length for fixed-size filters. For variable-size
    /// filters this is the worst-case admission/allocation bound instead.
    pub(crate) raw_len: RawLenFn,
    /// Parses the exact expanded length from a variable-size filter prefix.
    /// `None` means `raw_len` is exact.
    pub(crate) expanded_len: Option<ExpandedLenFn>,
    /// Inverse byte transform. Input is the exact decompressed group bytes.
    pub(crate) inverse: InverseFn,
}

pub(crate) fn admit(
    header: u8,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    inter: bool,
) -> Result<(&'static FilterSpec, usize), Error> {
    let spec = lookup(header >> 3).ok_or(BAD_FAST_LZ)?;
    if (spec.inter_only && !inter) || !spec.admits(channels, sample) {
        return Err(BAD_FAST_LZ);
    }
    let n = (spec.raw_len)(width, rows, channels, sample).ok_or(Error::TooLarge)?;
    if spec.expanded_len.is_none() && n > super::MAX_FAST_LZ_GROUP_RAW_BYTES {
        return Err(Error::TooLarge);
    }
    Ok((spec, n.min(super::MAX_FAST_LZ_GROUP_RAW_BYTES)))
}

impl FilterSpec {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reconstruct(
        &self,
        raw: &[u8],
        width: usize,
        rows: usize,
        channels: Channels,
        sample: SampleType,
        output: &mut [u8],
        stride: usize,
        scratch: &mut FilterScratch,
        check_row: &mut dyn FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        let exact = if let Some(parse) = self.expanded_len {
            parse(raw, width, rows, channels, sample)?
        } else {
            (self.raw_len)(width, rows, channels, sample).ok_or(Error::TooLarge)?
        };
        if raw.len() != exact {
            return Err(BAD_FAST_LZ);
        }
        scratch.select_word_width(match self.scratch {
            ScratchKind::None => 0,
            ScratchKind::Bytes => 1,
            ScratchKind::SampleWord => sample.bytes(),
        });
        (self.inverse)(
            raw, width, rows, channels, sample, output, stride, scratch, check_row,
        )
    }

    pub(crate) const fn admits(&self, channels: Channels, sample: SampleType) -> bool {
        (self.channels & (1u16 << channels as u16)) != 0
            && (self.samples & (1u16 << sample as u16)) != 0
            && (self.max_bpp == 0 || channels.count() * sample.bytes() <= self.max_bpp as usize)
    }
}

const fn chbit(channels: Channels) -> u16 {
    1u16 << channels as u16
}

const fn sbit(sample: SampleType) -> u16 {
    1u16 << sample as u16
}

const CH_1: u16 = chbit(Channels::Gray) | chbit(Channels::Scalar);
const CH_3: u16 = chbit(Channels::Rgb) | chbit(Channels::Oklab) | chbit(Channels::Perceptual);
const CH_4_ALPHA: u16 =
    chbit(Channels::Rgba) | chbit(Channels::OklabAlpha) | chbit(Channels::PerceptualAlpha);
const CH_4: u16 = CH_4_ALPHA | chbit(Channels::Cmyk);
const CH_3_4: u16 = CH_3 | CH_4;
const CH_MULTI: u16 = chbit(Channels::GrayAlpha) | CH_3_4;
const CH_ALL: u16 = CH_1 | CH_MULTI;

const S_U8: u16 = sbit(SampleType::U8);
#[cfg(feature = "extended")]
const S_1B: u16 = S_U8 | sbit(SampleType::I8);
#[cfg(not(feature = "extended"))]
const S_1B: u16 = S_U8;
const S_16: u16 = sbit(SampleType::U16) | sbit(SampleType::F16);
#[cfg(feature = "extended")]
const S_2B: u16 = S_16 | sbit(SampleType::I16);
#[cfg(not(feature = "extended"))]
const S_2B: u16 = S_16;
const S_NARROW: u16 = S_1B | S_2B;
#[cfg(feature = "extended")]
const S_32: u16 = sbit(SampleType::U32) | sbit(SampleType::I32) | sbit(SampleType::F32);
#[cfg(feature = "extended")]
const S_64: u16 = sbit(SampleType::U64) | sbit(SampleType::I64) | sbit(SampleType::F64);
#[cfg(feature = "extended")]
const S_WIDE: u16 = S_32 | S_64;
#[cfg(feature = "extended")]
const S_FAST_LZ: u16 = S_NARROW | S_WIDE;
#[cfg(not(feature = "extended"))]
const S_FAST_LZ: u16 = S_NARROW;

fn pixel_len(width: usize, rows: usize, channels: Channels, sample: SampleType) -> Option<usize> {
    width
        .checked_mul(rows)?
        .checked_mul(channels.count())?
        .checked_mul(sample.bytes())
}

fn planar_len(width: usize, rows: usize, channels: Channels, sample: SampleType) -> Option<usize> {
    pixel_len(width, rows, channels, sample)?.checked_add(super::super::planar_pred::pred_bytes(
        channels.count(),
        rows,
    ))
}

fn shared_row_len(
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Option<usize> {
    pixel_len(width, rows, channels, sample)?
        .checked_add(super::super::planar_pred::pred_bytes(1, rows))
}

/// Copies one raster row between native-endian memory and little-endian wire
/// byte order (`FILTER_RAW`). Zero-cost `copy_from_slice` on little-endian
/// targets or 1-byte samples.
#[inline]
pub(super) fn copy_wire_le_row(dst: &mut [u8], src: &[u8], sample_bytes: usize) {
    #[cfg(target_endian = "big")]
    if sample_bytes > 1 {
        for (d, s) in dst
            .chunks_exact_mut(sample_bytes)
            .zip(src.chunks_exact(sample_bytes))
        {
            for (db, &sb) in d.iter_mut().zip(s.iter().rev()) {
                *db = sb;
            }
        }
        return;
    }
    let _ = sample_bytes;
    dst.copy_from_slice(src);
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn forward_raw(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    let row_bytes = width
        .checked_mul(channels.count())
        .and_then(|n| n.checked_mul(sample.bytes()))
        .ok_or(Error::TooLarge)?;
    let len = row_bytes.checked_mul(rows).ok_or(Error::TooLarge)?;
    out.clear();
    if out.capacity() < len {
        *out = Vec::new();
        out.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
    }
    out.resize(len, 0);
    for y in 0..rows {
        copy_wire_le_row(
            &mut out[y * row_bytes..(y + 1) * row_bytes],
            &pixels[y * stride..][..row_bytes],
            sample.bytes(),
        );
    }
    Ok(())
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn forward_fixed<const ID: u8, const PLANAR: bool>(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    let got = if PLANAR {
        super::encode_group_planar(pixels, stride, width, rows, channels, sample, out)?
    } else {
        super::encode_group_filtered(pixels, stride, width, rows, channels, sample, out)?
    };
    if got == ID {
        Ok(())
    } else {
        Err(Error::InvalidInput("V4 fast-LZ filter selection"))
    }
}

fn inverse_raw(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    _scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let row_bytes = width * channels.count() * sample.bytes();
    for y in 0..rows {
        check_row()?;
        copy_wire_le_row(
            &mut output[y * stride..][..row_bytes],
            &raw[y * row_bytes..(y + 1) * row_bytes],
            sample.bytes(),
        );
    }
    Ok(())
}

fn inverse_pgd(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let ch = channels.count();
    if sample.bytes() == 1 {
        let decode = match ch {
            1 => super::decode_vdelta_gray8,
            3 => super::decode_pgd_rgb8,
            _ => super::decode_pgd_rgba8,
        };
        decode(
            raw,
            width,
            rows,
            output,
            stride,
            &mut scratch.prev8,
            check_row,
        )
    } else {
        let decode = match ch {
            1 => super::decode_split16_gray,
            3 => super::decode_pgd_rgb16,
            _ => super::decode_pgd_rgba16,
        };
        decode(
            raw,
            width,
            rows,
            output,
            stride,
            &mut scratch.prev16,
            check_row,
        )
    }
}
fn inverse_planar(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    super::super::planar_pred::decode_group(
        raw,
        width,
        rows,
        channels.count(),
        sample.bytes(),
        output,
        stride,
        &mut scratch.prev8,
        &mut scratch.prev16,
        check_row,
        BAD_FAST_LZ,
    )
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn forward_planar_plain(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    let sign_flip = matches!(sample, SampleType::I8 | SampleType::I16);
    super::super::planar_pred::encode_group_mode(
        pixels,
        stride,
        width,
        rows,
        channels.count(),
        sample.bytes(),
        false,
        sign_flip,
        out,
    )
}

fn inverse_planar_plain(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let sign_flip = matches!(sample, SampleType::I8 | SampleType::I16);
    super::super::planar_pred::decode_group_mode(
        raw,
        width,
        rows,
        channels.count(),
        sample.bytes(),
        false,
        sign_flip,
        output,
        stride,
        &mut scratch.prev8,
        &mut scratch.prev16,
        check_row,
        BAD_FAST_LZ,
    )
}

// Keep one definition per transform, then split it at compile time. A decoder
// that links the default features can discard the encoder function pointers.
struct Entry {
    spec: FilterSpec,
    #[cfg(feature = "encode")]
    forward: ForwardFn,
}
macro_rules! spec {
    ($id:expr, $scratch:expr, $ch:expr, $sample:expr, $planar:expr, $len:ident, $inverse:expr, $forward:expr) => {
        Entry {
            spec: FilterSpec {
                id: $id,
                inter_only: false,
                scratch: $scratch,
                channels: $ch,
                samples: $sample,
                max_bpp: 0,
                #[cfg(feature = "encode")]
                planar: $planar,
                raw_len: $len,
                expanded_len: None,
                inverse: $inverse,
            },
            #[cfg(feature = "encode")]
            forward: $forward,
        }
    };
}

macro_rules! spec_fixed {
    ($id:expr, $ch:expr, $sample:expr, $len:ident, $inverse:ident, $planar:expr) => {
        spec!(
            $id,
            ScratchKind::SampleWord,
            $ch,
            $sample,
            $planar,
            $len,
            $inverse,
            forward_fixed::<$id, $planar>
        )
    };
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn forward_inter_unsupported(
    _pixels: &[u8],
    _stride: usize,
    _width: usize,
    _rows: usize,
    _channels: Channels,
    _sample: SampleType,
    _out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    Err(Error::InvalidInput(
        "V4 fast-LZ inter filter requires reference frame",
    ))
}

#[allow(clippy::too_many_arguments)]
fn inverse_temp_sub_reg(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    _scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let bpp = channels.count() * sample.bytes();
    super::super::inter_delta::inverse_temp_sub(raw, width, rows, bpp, output, stride, check_row)
}

#[allow(clippy::too_many_arguments)]
fn inverse_temp_sub_sg_planar_reg(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    _sample: SampleType,
    output: &mut [u8],
    stride: usize,
    _scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    super::super::inter_delta::inverse_temp_sub_sg_planar(
        raw, width, rows, channels, output, stride, check_row,
    )
}

fn temp_span8_up_expanded_len(
    data: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Result<usize, Error> {
    super::super::inter_delta::temp_span8_expanded_len(data, width, rows, channels, sample, false)
}

fn temp_span8_delta_expanded_len(
    data: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
) -> Result<usize, Error> {
    super::super::inter_delta::temp_span8_expanded_len(data, width, rows, channels, sample, true)
}

#[allow(clippy::too_many_arguments)]
fn inverse_temp_span8_up_reg(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    _scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    super::super::inter_delta::inverse_temp_span8(
        raw, width, rows, channels, sample, false, output, stride, check_row,
    )
}

#[allow(clippy::too_many_arguments)]
fn inverse_temp_span8_delta_reg(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    _scratch: &mut FilterScratch,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    super::super::inter_delta::inverse_temp_span8(
        raw, width, rows, channels, sample, true, output, stride, check_row,
    )
}

macro_rules! row_filter {
    ($id:ident, $scratch:expr, $ch:expr, $sample:expr, $len:ident) => {
        spec!(
            $id,
            $scratch,
            $ch,
            $sample,
            false,
            $len,
            rowmix::inverse::<$id>,
            rowmix::forward::<$id>
        )
    };
}

/// Filter ids `0..=24` are dense and ascending; lookup of every unassigned id
/// (`>= 25`, and `12..=13` without `extended`) fails closed here.
const ENTRIES: &[Entry] = &[
    spec!(
        FILTER_RAW,
        ScratchKind::None,
        CH_ALL,
        S_FAST_LZ,
        false,
        pixel_len,
        inverse_raw,
        forward_raw
    ),
    spec_fixed!(
        FILTER_PGD8,
        CH_1 | CH_3_4,
        S_1B,
        pixel_len,
        inverse_pgd,
        false
    ),
    spec_fixed!(
        FILTER_PGD16,
        CH_1 | CH_3_4,
        S_2B,
        pixel_len,
        inverse_pgd,
        false
    ),
    spec_fixed!(
        FILTER_PLANAR8,
        CH_1 | CH_3_4,
        S_1B,
        planar_len,
        inverse_planar,
        true
    ),
    spec_fixed!(
        FILTER_PLANAR16,
        CH_1 | CH_3_4,
        S_2B,
        planar_len,
        inverse_planar,
        true
    ),
    row_filter!(SG_SUB, ScratchKind::Bytes, CH_3, S_1B, pixel_len),
    row_filter!(SG_PLANES, ScratchKind::Bytes, CH_3_4, S_1B, shared_row_len),
    row_filter!(
        SG_PLANES_MED,
        ScratchKind::Bytes,
        CH_3,
        S_1B,
        shared_row_len
    ),
    row_filter!(
        PACKED_SG_MED,
        ScratchKind::Bytes,
        CH_3,
        S_1B,
        shared_row_len
    ),
    row_filter!(
        BYTE_PLANES,
        ScratchKind::None,
        CH_ALL,
        S_FAST_LZ & !S_1B,
        pixel_len
    ),
    row_filter!(
        MIX_PLANES,
        ScratchKind::Bytes,
        CH_ALL,
        S_FAST_LZ,
        shared_row_len
    ),
    Entry {
        spec: FilterSpec {
            id: FILTER_BYTE_PLANES_SMART,
            inter_only: false,
            scratch: ScratchKind::Bytes,
            channels: CH_ALL,
            samples: S_FAST_LZ,
            max_bpp: 0,
            #[cfg(feature = "encode")]
            planar: false,
            raw_len: super::smart_planes::smart_planes_len_cap,
            expanded_len: Some(super::smart_planes::smart_planes_expanded_len),
            inverse: super::smart_planes::inverse_smart_planes,
        },
        #[cfg(feature = "encode")]
        forward: super::smart_planes::forward_smart_planes,
    },
    #[cfg(feature = "extended")]
    spec!(
        FILTER_ORDERED_WIDE,
        ScratchKind::None,
        CH_ALL,
        S_WIDE,
        false,
        pixel_len,
        super::wide::inverse_ordered_wide,
        super::wide::forward_ordered_wide
    ),
    #[cfg(feature = "extended")]
    spec!(
        FILTER_PLANAR_WIDE,
        ScratchKind::SampleWord,
        CH_ALL,
        S_WIDE,
        true,
        shared_row_len,
        super::wide::inverse_planar_wide,
        super::wide::forward_planar_wide
    ),
    Entry {
        spec: FilterSpec {
            id: FILTER_ROWMIX_SG,
            inter_only: false,
            scratch: ScratchKind::Bytes,
            channels: CH_3_4,
            samples: S_1B,
            max_bpp: 0,
            #[cfg(feature = "encode")]
            planar: false,
            raw_len: super::packed::packed_rowmix_len,
            expanded_len: None,
            inverse: super::packed::inverse_packed_rowmix_sg_u8,
        },
        #[cfg(feature = "encode")]
        forward: super::packed::forward_packed_rowmix_sg_u8,
    },
    Entry {
        spec: FilterSpec {
            id: FILTER_PALETTE,
            inter_only: false,
            scratch: ScratchKind::None,
            channels: CH_3,
            samples: S_1B,
            max_bpp: 0,
            #[cfg(feature = "encode")]
            planar: false,
            raw_len: super::packed::packed_palette_len_cap,
            expanded_len: Some(super::packed::packed_palette_expanded_len),
            inverse: super::packed::inverse_packed_palette_rgb8,
        },
        #[cfg(feature = "encode")]
        forward: super::packed::forward_packed_palette_rgb8,
    },
    spec!(
        FILTER_PLANAR_PLAIN,
        ScratchKind::SampleWord,
        CH_ALL,
        S_NARROW,
        true,
        planar_len,
        inverse_planar_plain,
        forward_planar_plain
    ),
    spec!(
        FILTER_RAW_PLANES,
        ScratchKind::None,
        CH_MULTI,
        S_1B,
        false,
        pixel_len,
        super::packed::inverse_raw_planes_u8,
        super::packed::forward_raw_planes_u8
    ),
    Entry {
        spec: FilterSpec {
            id: FILTER_OPAQUE_RGBA_RGB,
            inter_only: false,
            scratch: ScratchKind::Bytes,
            channels: CH_4_ALPHA,
            samples: S_U8,
            max_bpp: 0,
            #[cfg(feature = "encode")]
            planar: false,
            raw_len: super::packed::opaque_rgba_rgb_len_cap,
            expanded_len: Some(super::packed::opaque_rgba_rgb_expanded_len),
            inverse: super::packed::inverse_opaque_rgba_rgb,
        },
        #[cfg(feature = "encode")]
        forward: super::packed::forward_opaque_rgba_rgb,
    },
    Entry {
        spec: FilterSpec {
            id: FILTER_PALETTE_ROWMIX,
            inter_only: false,
            scratch: ScratchKind::Bytes,
            channels: CH_3_4,
            samples: S_1B,
            max_bpp: 0,
            #[cfg(feature = "encode")]
            planar: false,
            raw_len: super::packed::palette_rowmix_len_cap,
            expanded_len: Some(super::packed::palette_rowmix_expanded_len),
            inverse: super::packed::inverse_palette_rowmix_u8,
        },
        #[cfg(feature = "encode")]
        forward: super::packed::forward_palette_rowmix_u8,
    },
    Entry {
        spec: FilterSpec {
            id: FILTER_SPAN8_SKIP,
            inter_only: false,
            scratch: ScratchKind::None,
            channels: CH_ALL,
            samples: S_FAST_LZ,
            max_bpp: 4,
            #[cfg(feature = "encode")]
            planar: false,
            raw_len: super::span8::span8_skip_len_cap,
            expanded_len: Some(super::span8::span8_skip_expanded_len),
            inverse: super::span8::inverse_span8_skip_u8,
        },
        #[cfg(feature = "encode")]
        forward: super::span8::forward_span8_skip_u8,
    },
    Entry {
        spec: FilterSpec {
            id: FILTER_TEMP_SUB,
            inter_only: true,
            scratch: ScratchKind::None,
            channels: CH_ALL,
            samples: S_FAST_LZ,
            max_bpp: 0,
            #[cfg(feature = "encode")]
            planar: false,
            raw_len: pixel_len,
            expanded_len: None,
            inverse: inverse_temp_sub_reg,
        },
        #[cfg(feature = "encode")]
        forward: forward_inter_unsupported,
    },
    Entry {
        spec: FilterSpec {
            id: FILTER_TEMP_SUB_SG_PLANAR,
            inter_only: true,
            scratch: ScratchKind::None,
            channels: CH_3_4,
            samples: S_1B,
            max_bpp: 0,
            #[cfg(feature = "encode")]
            planar: false,
            raw_len: pixel_len,
            expanded_len: None,
            inverse: inverse_temp_sub_sg_planar_reg,
        },
        #[cfg(feature = "encode")]
        forward: forward_inter_unsupported,
    },
    Entry {
        spec: FilterSpec {
            id: FILTER_TEMP_SPAN8_UP,
            inter_only: true,
            scratch: ScratchKind::None,
            channels: CH_ALL,
            samples: S_FAST_LZ,
            max_bpp: 4,
            #[cfg(feature = "encode")]
            planar: false,
            raw_len: super::super::inter_delta::temp_span8_len_cap,
            expanded_len: Some(temp_span8_up_expanded_len),
            inverse: inverse_temp_span8_up_reg,
        },
        #[cfg(feature = "encode")]
        forward: forward_inter_unsupported,
    },
    Entry {
        spec: FilterSpec {
            id: FILTER_TEMP_SPAN8_DELTA,
            inter_only: true,
            scratch: ScratchKind::None,
            channels: CH_ALL,
            samples: S_FAST_LZ,
            max_bpp: 4,
            #[cfg(feature = "encode")]
            planar: false,
            raw_len: super::super::inter_delta::temp_span8_len_cap,
            expanded_len: Some(temp_span8_delta_expanded_len),
            inverse: inverse_temp_span8_delta_reg,
        },
        #[cfg(feature = "encode")]
        forward: forward_inter_unsupported,
    },
];
pub(crate) static FILTERS: &[FilterSpec] = &{
    let mut out = [ENTRIES[0].spec; ENTRIES.len()];
    let mut i = 0;
    while i < out.len() {
        out[i] = ENTRIES[i].spec;
        i += 1;
    }
    out
};
#[cfg(feature = "encode")]
const FILTER_SLOTS: usize = FILTER_TEMP_SPAN8_DELTA as usize + 1;
#[cfg(feature = "encode")]
static FORWARD: [ForwardFn; FILTER_SLOTS] = {
    let mut out = [forward_inter_unsupported as ForwardFn; FILTER_SLOTS];
    let mut i = 0;
    while i < ENTRIES.len() {
        out[ENTRIES[i].spec.id as usize] = ENTRIES[i].forward;
        i += 1;
    }
    out
};
#[cfg(feature = "encode")]
impl FilterSpec {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        pixels: &[u8],
        stride: usize,
        width: usize,
        rows: usize,
        channels: Channels,
        sample: SampleType,
        out: &mut Vec<u8>,
        pulse: &dyn Pulse,
    ) -> Result<(), Error> {
        FORWARD[self.id as usize](pixels, stride, width, rows, channels, sample, out, pulse)
    }
}

#[cfg(feature = "encode")]
const fn is_screened_candidate(id: u8) -> bool {
    matches!(
        id,
        FILTER_ROWMIX_SG | FILTER_PALETTE | FILTER_BYTE_PLANES_SMART
    )
}

/// Production filters excluded from default automatic search to preserve
/// encoder speed on ordinary inputs (still admitted by the decoder and
/// selectable by explicit/high-search callers).
#[cfg(feature = "encode")]
fn is_explicit_only_candidate(id: u8) -> bool {
    (SG_SUB..=MIX_PLANES).contains(&id) || matches!(id, FILTER_RAW_PLANES | FILTER_OPAQUE_RGBA_RGB)
}

/// Ordered filter ids evaluated on the 8-row LZ77 strip by `SampledFast`
/// (`UltraFast` / `Light`). Every candidate here decodes faster than or equal
/// to the natural `PGD` filter so Instant-tier decode speed is preserved or
/// improved. Non-RGB8/RGBA8 formats probe only the zero-alloc content-gated
/// `FILTER_BYTE_PLANES_SMART` filter and run their natural filter directly
/// whenever no byte plane has structural savings.
#[cfg(feature = "encode")]
pub(crate) const fn sampled_fast_candidates(
    channels: Channels,
    sample: SampleType,
) -> &'static [u8] {
    match (channels, sample) {
        (Channels::Rgb, SampleType::U8) => &[
            FILTER_PGD8,
            FILTER_RAW,
            FILTER_SPAN8_SKIP,
            FILTER_PALETTE,
            FILTER_PALETTE_ROWMIX,
            FILTER_BYTE_PLANES_SMART,
        ],
        (Channels::Rgba, SampleType::U8) => &[
            FILTER_PGD8,
            FILTER_RAW,
            FILTER_SPAN8_SKIP,
            FILTER_PALETTE_ROWMIX,
            FILTER_BYTE_PLANES_SMART,
        ],
        _ => &[FILTER_BYTE_PLANES_SMART],
    }
}

/// Formats whose natural fast-LZ filter is one of the dedicated narrow `1..=4`
/// filters (`Gray`/`Scalar`/`Rgb`/`Rgba` × `U8`/`U16`/`F16`). Non-RGB multi-channel
/// layouts (`GrayAlpha`, `Cmyk`, `Oklab*`, `Perceptual*`) and signed `I8`/`I16`
/// default to `FILTER_PLANAR_PLAIN` (`18`) so default encoding avoids green-delta
/// assumptions on non-RGB spaces.
#[cfg(feature = "encode")]
const fn has_natural_narrow_filter(channels: Channels, sample: SampleType) -> bool {
    matches!(
        channels,
        Channels::Gray | Channels::Scalar | Channels::Rgb | Channels::Rgba
    ) && matches!(sample, SampleType::U8 | SampleType::U16 | SampleType::F16)
}

/// Encode-side filter candidates for one format. The natural packed/planar
/// filter remains first (and wins ties); when `allow_screened_candidates` is true,
/// the screened candidates for the same format follow so the writer can
/// compare their per-group cost. Non-RGB narrow layouts and signed `I8`/`I16`
/// select the per-plane planar predictor (`FILTER_PLANAR_PLAIN`).
#[cfg(feature = "encode")]
pub(crate) fn encode_candidates(
    channels: Channels,
    sample: SampleType,
    planar: bool,
    allow_screened_candidates: bool,
) -> impl Iterator<Item = &'static FilterSpec> {
    let natural_narrow = has_natural_narrow_filter(channels, sample);
    let is_narrow = sample.bytes() <= 2;
    let is_natural = move |spec: &&FilterSpec| {
        if spec.inter_only
            || spec.id == FILTER_RAW
            || spec.id == FILTER_PALETTE_ROWMIX
            || spec.id == FILTER_SPAN8_SKIP
            || is_explicit_only_candidate(spec.id)
            || is_screened_candidate(spec.id)
            || !spec.admits(channels, sample)
        {
            return false;
        }
        if spec.id == FILTER_PLANAR_PLAIN {
            return !natural_narrow;
        }
        if is_narrow && !natural_narrow {
            // Dedicated 1..=4 filters (PGD / SubGreen planar) are admitted on
            // non-RGB / signed narrow formats, but excluded from default fast
            // search so non-RGB layouts use `FILTER_PLANAR_PLAIN` by default.
            return false;
        }
        spec.planar == planar
    };
    let is_screened = move |spec: &&FilterSpec| {
        allow_screened_candidates
            && ((is_screened_candidate(spec.id)
                && (spec.id != FILTER_ROWMIX_SG
                    || matches!(channels, Channels::Rgb | Channels::Rgba)))
                || (spec.id == FILTER_RAW && sample.bytes() >= 2))
            && spec.admits(channels, sample)
    };
    FILTERS
        .iter()
        .filter(is_natural)
        .chain(FILTERS.iter().filter(is_screened))
}

pub(crate) fn lookup(id: u8) -> Option<&'static FilterSpec> {
    #[cfg(feature = "extended")]
    {
        FILTERS.get(id as usize)
    }
    #[cfg(not(feature = "extended"))]
    {
        FILTERS.iter().find(|spec| spec.id == id)
    }
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    const ALL_LAYOUTS: [Channels; 10] = [
        Channels::Gray,
        Channels::GrayAlpha,
        Channels::Rgb,
        Channels::Rgba,
        Channels::Cmyk,
        Channels::Oklab,
        Channels::OklabAlpha,
        Channels::Scalar,
        Channels::Perceptual,
        Channels::PerceptualAlpha,
    ];

    fn admitted_formats() -> Vec<(Channels, SampleType)> {
        let mut samples = alloc::vec![SampleType::U8, SampleType::U16, SampleType::F16];
        #[cfg(feature = "extended")]
        samples.extend_from_slice(&[
            SampleType::I8,
            SampleType::I16,
            SampleType::U32,
            SampleType::I32,
            SampleType::F32,
            SampleType::U64,
            SampleType::I64,
            SampleType::F64,
        ]);
        let mut out = Vec::with_capacity(ALL_LAYOUTS.len() * samples.len());
        for &ch in &ALL_LAYOUTS {
            for &st in &samples {
                out.push((ch, st));
            }
        }
        out
    }

    fn filter_pair(channels: Channels, sample: SampleType) -> (u8, u8) {
        match (channels, sample) {
            (
                Channels::Rgb | Channels::Rgba | Channels::Gray | Channels::Scalar,
                SampleType::U8,
            ) => (FILTER_PGD8, FILTER_PLANAR8),
            (
                Channels::Rgb | Channels::Rgba | Channels::Gray | Channels::Scalar,
                SampleType::U16 | SampleType::F16,
            ) => (FILTER_PGD16, FILTER_PLANAR16),
            (_, SampleType::U8 | SampleType::U16 | SampleType::F16) => {
                (FILTER_PLANAR_PLAIN, FILTER_PLANAR_PLAIN)
            }
            #[cfg(feature = "extended")]
            (_, SampleType::I8 | SampleType::I16) => (FILTER_PLANAR_PLAIN, FILTER_PLANAR_PLAIN),
            #[cfg(feature = "extended")]
            (
                _,
                SampleType::U32
                | SampleType::I32
                | SampleType::F32
                | SampleType::U64
                | SampleType::I64
                | SampleType::F64,
            ) => (FILTER_ORDERED_WIDE, FILTER_PLANAR_WIDE),
            #[cfg(not(feature = "extended"))]
            _ => (FILTER_RAW, FILTER_RAW),
        }
    }

    #[test]
    fn registry_admission_matches_assigned_ids() {
        for pair in FILTERS.windows(2) {
            assert!(pair[0].id < pair[1].id, "filter ids are strictly ascending");
        }
        #[cfg(feature = "extended")]
        for (i, spec) in FILTERS.iter().enumerate() {
            assert_eq!(
                spec.id as usize, i,
                "extended filter ids are contiguous 0..=24"
            );
        }
        #[cfg(not(feature = "extended"))]
        {
            assert!(lookup(12).is_none());
            assert!(lookup(13).is_none());
        }
        for (channels, sample) in admitted_formats() {
            let (packed, planar) = filter_pair(channels, sample);
            let ch = channels.count();
            let sb = sample.bytes();
            let bpp = ch * sb;
            let is_1b = sb == 1;
            let is_2b = sb == 2;
            let is_wide = sb >= 4;
            for id in 0..=24u8 {
                let want = match id {
                    FILTER_RAW | FILTER_TEMP_SUB | MIX_PLANES | FILTER_BYTE_PLANES_SMART => true,
                    SG_SUB | SG_PLANES_MED | PACKED_SG_MED => ch == 3 && is_1b,
                    SG_PLANES => ch >= 3 && is_1b,
                    BYTE_PLANES => sb > 1,
                    FILTER_PGD8 | FILTER_PLANAR8 => ch != 2 && is_1b,
                    FILTER_PGD16 | FILTER_PLANAR16 => ch != 2 && is_2b,
                    FILTER_PALETTE => ch == 3 && is_1b,
                    12 | 13 => cfg!(feature = "extended") && is_wide,
                    FILTER_ROWMIX_SG | FILTER_PALETTE_ROWMIX | FILTER_TEMP_SUB_SG_PLANAR => {
                        matches!(ch, 3 | 4) && is_1b
                    }
                    FILTER_PLANAR_PLAIN => is_1b || is_2b,
                    FILTER_RAW_PLANES => ch >= 2 && is_1b,
                    FILTER_OPAQUE_RGBA_RGB => {
                        ch == 4 && channels.has_alpha() && sample == SampleType::U8
                    }
                    FILTER_SPAN8_SKIP | FILTER_TEMP_SPAN8_UP | FILTER_TEMP_SPAN8_DELTA => {
                        (1..=4).contains(&bpp)
                    }
                    _ => false,
                };
                let got = lookup(id).is_some_and(|spec| spec.admits(channels, sample));
                assert_eq!(got, want, "id {id} for {channels:?}/{sample:?}");
            }
            assert_eq!(
                encode_candidates(channels, sample, false, false)
                    .next()
                    .map(|s| s.id),
                Some(packed)
            );
            assert_eq!(
                encode_candidates(channels, sample, true, false)
                    .next()
                    .map(|s| s.id),
                Some(planar)
            );
            assert_eq!(encode_candidates(channels, sample, false, false).count(), 1);
        }
        assert!(lookup(25).is_none(), "filter id 25 must be unassigned");
        assert!(lookup(255).is_none());
    }

    #[test]
    fn registry_forward_inverse_roundtrips_every_admitted_format() {
        let (width, rows) = (19usize, 17usize);
        for (channels, sample) in admitted_formats() {
            let bpp = channels.count() * sample.bytes();
            let row_bytes = width * bpp;
            let pixels: Vec<u8> = (0..row_bytes * rows)
                .map(|i| {
                    let x = (i / bpp) % width;
                    let y = i / (width * bpp);
                    if matches!(channels.count(), 3 | 4) && sample.bytes() == 1 {
                        // Keep 3/4-ch 1-byte formats within 73 colors and alpha=255
                        // so palette, palette-rowmix, and opaque-RGBA forward paths
                        // are all exercised rather than rejected.
                        let px = i / bpp;
                        let c = i % bpp;
                        if c == 3 {
                            255
                        } else {
                            let idx = (x * 7 + y * 11 + px) % 73;
                            (idx * 19 + c * 43) as u8
                        }
                    } else {
                        (x as u32 * 31 + y as u32 * 17 + (i % bpp) as u32 * 13) as u8
                    }
                })
                .collect();
            for spec in FILTERS
                .iter()
                .filter(|spec| !spec.inter_only && spec.admits(channels, sample))
            {
                let mut filtered = Vec::new();
                spec.forward(
                    &pixels,
                    row_bytes,
                    width,
                    rows,
                    channels,
                    sample,
                    &mut filtered,
                    &how_far::NoPulse,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "filter {} forward for {channels:?}/{sample:?}: {e:?}",
                        spec.id
                    )
                });
                let len_bound = (spec.raw_len)(width, rows, channels, sample).unwrap();
                if let Some(parse_len) = spec.expanded_len {
                    assert!(
                        filtered.len() <= len_bound,
                        "filter {} length bound",
                        spec.id
                    );
                    assert_eq!(
                        parse_len(&filtered, width, rows, channels, sample).unwrap(),
                        filtered.len(),
                        "filter {} self-describing length",
                        spec.id
                    );
                } else {
                    assert_eq!(filtered.len(), len_bound, "filter {} raw length", spec.id);
                }

                let stride = row_bytes + 7;
                let extent = (rows - 1) * stride + row_bytes;
                let mut out = alloc::vec![0x5au8; extent];
                let mut scratch = FilterScratch::default();
                let mut polled = 0usize;
                (spec.inverse)(
                    &filtered,
                    width,
                    rows,
                    channels,
                    sample,
                    &mut out,
                    stride,
                    &mut scratch,
                    &mut || {
                        polled += 1;
                        Ok(())
                    },
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "filter {} inverse for {channels:?}/{sample:?}: {e:?}",
                        spec.id
                    )
                });
                assert_eq!(polled, rows, "filter {} row polls", spec.id);
                for y in 0..rows {
                    assert_eq!(
                        &out[y * stride..y * stride + row_bytes],
                        &pixels[y * row_bytes..(y + 1) * row_bytes],
                        "filter {} row {y}",
                        spec.id
                    );
                    if y + 1 < rows {
                        assert!(
                            out[y * stride + row_bytes..(y + 1) * stride]
                                .iter()
                                .all(|&b| b == 0x5a),
                            "filter {} wrote row padding",
                            spec.id
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn opaque_rgba_reconstructs_every_admitted_inner_rgb_filter() {
        let mut seen = Vec::new();
        for w in [1, 7, 16, 17, 31, 65, 129] {
            let h = 9;
            let rgb: Vec<_> = (0..w * h * 3)
                .map(|i| ((i / 3 % 107 + i % 3 * 37) % 256) as u8)
                .collect();
            let rgba: Vec<_> = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect();
            let st = SampleType::U8;
            for spec in FILTERS
                .iter()
                .filter(|s| !s.inter_only && s.admits(Channels::Rgb, st))
            {
                let mut body = Vec::new();
                spec.forward(
                    &rgb,
                    w * 3,
                    w,
                    h,
                    Channels::Rgb,
                    st,
                    &mut body,
                    &how_far::NoPulse,
                )
                .unwrap();
                body.insert(0, spec.id);
                let mut out = vec![0xa5; rgba.len() + 47];
                (lookup(FILTER_OPAQUE_RGBA_RGB).unwrap().inverse)(
                    &body,
                    w,
                    h,
                    Channels::Rgba,
                    st,
                    &mut out,
                    w * 4,
                    &mut FilterScratch::default(),
                    &mut || Ok(()),
                )
                .unwrap();
                assert_eq!(rgba, out[..rgba.len()]);
                assert_eq!(&out[rgba.len()..], &[0xa5; 47]);
                if w == 1 {
                    seen.push(spec.id);
                }
            }
        }
        assert_eq!(seen, [0, 1, 3, 5, 6, 7, 8, 10, 11, 14, 15, 16, 17, 19, 20]);
    }

    #[test]
    fn scratch_reuses_byte_ring_without_retaining_stale_word_family() {
        let (w, h) = (512usize, 64usize);
        let ch = Channels::Rgb;
        let st = SampleType::U16;
        let stride = w * ch.count() * st.bytes();
        let pixels: Vec<u8> = (0..w * h * ch.count())
            .flat_map(|i| (((i * 131 + i / 17) as u16) ^ 0x1234).to_ne_bytes())
            .collect();

        let make_body = |id: u8| {
            let mut body = Vec::new();
            lookup(id)
                .unwrap()
                .forward(&pixels, stride, w, h, ch, st, &mut body, &how_far::NoPulse)
                .unwrap();
            body
        };
        let b2 = make_body(FILTER_PGD16);
        let b10 = make_body(MIX_PLANES);
        let b11 = make_body(FILTER_BYTE_PLANES_SMART);
        let b9 = make_body(BYTE_PLANES);

        let mut scratch = FilterScratch::default();
        let mut out = vec![0u8; stride * h];
        let mut run = |id: u8, body: &[u8], scratch: &mut FilterScratch| {
            out.fill(0);
            lookup(id)
                .unwrap()
                .reconstruct(
                    body,
                    w,
                    h,
                    ch,
                    st,
                    &mut out,
                    stride,
                    scratch,
                    &mut || Ok(()),
                )
                .unwrap();
            assert_eq!(out, pixels);
        };

        // Start with word-family PGD16 (`prev16`), then switch to byte-family
        // MIX_PLANES (`prev8`): `prev16` must be freed, never retained alongside `prev8`.
        run(FILTER_PGD16, &b2, &mut scratch);
        assert!(scratch.prev16.capacity() > 0);
        assert_eq!(scratch.prev8.capacity(), 0);

        run(MIX_PLANES, &b10, &mut scratch);
        assert!(scratch.prev8.capacity() > 0);
        assert_eq!(scratch.prev16.capacity(), 0);

        // Repeated byte-family calls (`10 -> 11 -> 10`) must reuse `prev8`
        // with zero allocations.
        let stats = allocation_counter::measure(|| {
            run(MIX_PLANES, &b10, &mut scratch);
            run(FILTER_BYTE_PLANES_SMART, &b11, &mut scratch);
            run(MIX_PLANES, &b10, &mut scratch);
        });
        assert_eq!(
            stats.count_total, 0,
            "byte-family reuse unexpectedly allocated: {stats:?}"
        );

        // ScratchKind::None (`BYTE_PLANES`) releases both scratch families.
        run(BYTE_PLANES, &b9, &mut scratch);
        assert_eq!(scratch.prev8.capacity(), 0);
        assert_eq!(scratch.prev16.capacity(), 0);
    }
}
