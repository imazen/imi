//! Ordered wide-word delta filters and planar per-row predictor variants.
//!
//! Words are ordered before prediction: unsigned words are unchanged, signed
//! words are sign-flipped, and IEEE floats use the standard total-order bit
//! map (flip every bit of negatives, flip only the sign bit of positives).
//! Residuals are wrapping differences in that ordered domain, zigzag-mapped at
//! the word width, and finally byte-shuffled. The packed word order is the
//! raster's native channel-interleaved order; planar filters prepend one
//! predictor id per pixel row, shared by every channel so the inverse can stay
//! fused with packed output interleaving. This is the 32/64-bit extension of
//! the study harness cited by the byte-filter lane brief.

#[cfg(feature = "encode")]
use alloc::vec;
use alloc::vec::Vec;

use super::registry::FilterScratch;
use crate::{Channels, Error, SampleType};

#[cfg(feature = "encode")]
use super::super::planar_pred::{PRED_GRAD, PRED_N, PRED_NONE};
use super::super::planar_pred::{PRED_W, pred_at, pred_bytes, validate_preds};

const BAD_WIDE: Error = Error::Corrupt("V4 fast-LZ wide filter");

trait WideWord: Copy {
    const BYTES: usize;
    const ZERO: Self;
    fn read_le(src: &[u8]) -> Self;
    fn write_le(self, dst: &mut [u8]);
    #[cfg(feature = "encode")]
    fn le_bytes(self) -> [u8; 8];
    fn add(self, rhs: Self) -> Self;
    #[cfg(feature = "encode")]
    fn sub(self, rhs: Self) -> Self;
    #[cfg(feature = "encode")]
    fn zigzag(self) -> Self;
    fn unzigzag(self) -> Self;
    #[cfg(feature = "encode")]
    fn signed_abs(self) -> u128;
    #[cfg(feature = "encode")]
    fn ordered(self, sample: SampleType) -> Self;
    fn unordered(self, sample: SampleType) -> Self;
}

impl WideWord for u32 {
    const BYTES: usize = 4;
    const ZERO: Self = 0;

    #[inline]
    fn read_le(src: &[u8]) -> Self {
        Self::from_le_bytes(src[..4].try_into().expect("u32 word"))
    }
    #[inline]
    fn write_le(self, dst: &mut [u8]) {
        dst[..4].copy_from_slice(&self.to_le_bytes());
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn le_bytes(self) -> [u8; 8] {
        let b = self.to_le_bytes();
        [b[0], b[1], b[2], b[3], 0, 0, 0, 0]
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn zigzag(self) -> Self {
        let s = self as i32;
        ((s << 1) ^ (s >> 31)) as u32
    }
    #[inline]
    fn unzigzag(self) -> Self {
        (self >> 1) ^ 0u32.wrapping_sub(self & 1)
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn signed_abs(self) -> u128 {
        u128::from((self as i32).unsigned_abs())
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn ordered(self, sample: SampleType) -> Self {
        match sample {
            SampleType::U32 => self,
            SampleType::I32 => self ^ 0x8000_0000,
            SampleType::F32 => {
                if self & 0x8000_0000 != 0 {
                    !self
                } else {
                    self | 0x8000_0000
                }
            }
            _ => unreachable!("u32 wide filter sample"),
        }
    }
    #[inline]
    fn unordered(self, sample: SampleType) -> Self {
        match sample {
            SampleType::U32 => self,
            SampleType::I32 => self ^ 0x8000_0000,
            SampleType::F32 => {
                if self & 0x8000_0000 != 0 {
                    self & 0x7fff_ffff
                } else {
                    !self
                }
            }
            _ => unreachable!("u32 wide filter sample"),
        }
    }
}

impl WideWord for u64 {
    const BYTES: usize = 8;
    const ZERO: Self = 0;

    #[inline]
    fn read_le(src: &[u8]) -> Self {
        Self::from_le_bytes(src[..8].try_into().expect("u64 word"))
    }
    #[inline]
    fn write_le(self, dst: &mut [u8]) {
        dst[..8].copy_from_slice(&self.to_le_bytes());
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn le_bytes(self) -> [u8; 8] {
        self.to_le_bytes()
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn zigzag(self) -> Self {
        let s = self as i64;
        ((s << 1) ^ (s >> 63)) as u64
    }
    #[inline]
    fn unzigzag(self) -> Self {
        (self >> 1) ^ 0u64.wrapping_sub(self & 1)
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn signed_abs(self) -> u128 {
        u128::from((self as i64).unsigned_abs())
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn ordered(self, sample: SampleType) -> Self {
        match sample {
            SampleType::U64 => self,
            SampleType::I64 => self ^ 0x8000_0000_0000_0000,
            SampleType::F64 => {
                if self & 0x8000_0000_0000_0000 != 0 {
                    !self
                } else {
                    self | 0x8000_0000_0000_0000
                }
            }
            _ => unreachable!("u64 wide filter sample"),
        }
    }
    #[inline]
    fn unordered(self, sample: SampleType) -> Self {
        match sample {
            SampleType::U64 => self,
            SampleType::I64 => self ^ 0x8000_0000_0000_0000,
            SampleType::F64 => {
                if self & 0x8000_0000_0000_0000 != 0 {
                    self & 0x7fff_ffff_ffff_ffff
                } else {
                    !self
                }
            }
            _ => unreachable!("u64 wide filter sample"),
        }
    }
}

#[cfg(feature = "encode")]
#[inline]
fn write_shuffled_word<W: WideWord>(out: &mut [u8], nwords: usize, index: usize, z: W) {
    let bytes = z.le_bytes();
    for (k, &b) in bytes[..W::BYTES].iter().enumerate() {
        out[k * nwords + index] = b;
    }
}

/// Forward fixed ordered W-delta (north on the first column) + zigzag + shuffle.
#[cfg(feature = "encode")]
fn forward_ordered_word<W: WideWord>(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    let ch = channels.count();
    let row_words = width * ch;
    let nwords = row_words * rows;
    out.clear();
    out.try_reserve_exact(nwords * W::BYTES)
        .map_err(|_| Error::TooLarge)?;
    out.resize(nwords * W::BYTES, 0);

    let mut prev = vec![W::ZERO; row_words];
    for y in 0..rows {
        let mut west = [W::ZERO; 4];
        let row = &pixels[y * stride..][..row_words * W::BYTES];
        for x in 0..width {
            for c in 0..ch {
                let index = (y * width + x) * ch + c;
                let pos = (x * ch + c) * W::BYTES;
                let ord = W::read_le(&row[pos..]).ordered(sample);
                let pred = if x != 0 {
                    west[c]
                } else if y != 0 {
                    prev[x * ch + c]
                } else {
                    W::ZERO
                };
                let z = ord.sub(pred).zigzag();
                write_shuffled_word(out, nwords, index, z);
                west[c] = ord;
                prev[x * ch + c] = ord;
            }
        }
    }
    Ok(())
}

/// Chooses one predictor shared by every channel in a pixel row and emits
/// channel-planar zigzag residuals for that row.
#[cfg(feature = "encode")]
fn forward_row_shared_wide<W: WideWord>(
    cur: &[W],
    prev: Option<&[W]>,
    width: usize,
    channels: usize,
    residuals: &mut [W],
) -> u8 {
    let mut cost = [0u128; 4];
    for c in 0..channels {
        let row = &cur[c * width..(c + 1) * width];
        cost[usize::from(PRED_NONE)] += row.iter().map(|&v| v.signed_abs()).sum::<u128>();
        let mut west = W::ZERO;
        for &v in row {
            cost[usize::from(PRED_W)] += v.sub(west).signed_abs();
            west = v;
        }
    }
    let mut best = if cost[usize::from(PRED_W)] < cost[usize::from(PRED_NONE)] {
        PRED_W
    } else {
        PRED_NONE
    };
    if let Some(n) = prev {
        for c in 0..channels {
            let row = &cur[c * width..(c + 1) * width];
            let nrow = &n[c * width..(c + 1) * width];
            let mut west_v = W::ZERO;
            let mut northwest = W::ZERO;
            for x in 0..width {
                let v = row[x];
                let nv = nrow[x];
                cost[usize::from(PRED_N)] += v.sub(nv).signed_abs();
                let grad = west_v.add(nv).sub(northwest);
                cost[usize::from(PRED_GRAD)] += v.sub(grad).signed_abs();
                west_v = v;
                northwest = nv;
            }
        }
        for mode in [PRED_N, PRED_GRAD] {
            if cost[usize::from(mode)] < cost[usize::from(best)] {
                best = mode;
            }
        }
    }

    for c in 0..channels {
        let row = &cur[c * width..(c + 1) * width];
        let mut west_v = W::ZERO;
        let mut northwest = W::ZERO;
        for x in 0..width {
            let v = row[x];
            let nv = prev.map_or(W::ZERO, |n| n[c * width + x]);
            let pred = match best {
                PRED_NONE => W::ZERO,
                PRED_W => west_v,
                PRED_N => nv,
                _ => west_v.add(nv).sub(northwest),
            };
            residuals[c * width + x] = v.sub(pred).zigzag();
            west_v = v;
            northwest = nv;
        }
    }
    best
}

/// Forward planar per-row predictor filter + zigzag + byte shuffle.
#[cfg(feature = "encode")]
fn forward_planar_word<W: WideWord>(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    let ch = channels.count();
    let row_words = width * ch;
    let nwords = row_words * rows;
    let np = pred_bytes(1, rows);
    out.clear();
    out.try_reserve_exact(np + nwords * W::BYTES)
        .map_err(|_| Error::TooLarge)?;
    out.resize(np + nwords * W::BYTES, 0);
    let (packed, body) = out.split_at_mut(np);

    let mut ids = vec![0u8; rows];
    let mut cur = vec![W::ZERO; row_words];
    let mut prev = vec![W::ZERO; row_words];
    let mut residuals = vec![W::ZERO; row_words];
    for y in 0..rows {
        let row = &pixels[y * stride..][..row_words * W::BYTES];
        for x in 0..width {
            for c in 0..ch {
                let pos = (x * ch + c) * W::BYTES;
                cur[c * width + x] = W::read_le(&row[pos..]).ordered(sample);
            }
        }
        let rowprev = (y != 0).then_some(prev.as_slice());
        let mode = forward_row_shared_wide(&cur, rowprev, width, ch, &mut residuals);
        ids[y] = mode;
        for c in 0..ch {
            for x in 0..width {
                let index = (y * width + x) * ch + c;
                write_shuffled_word(body, nwords, index, residuals[c * width + x]);
            }
        }
        core::mem::swap(&mut cur, &mut prev);
    }
    for (i, &id) in ids.iter().enumerate() {
        packed[i >> 2] |= id << ((i & 3) * 2);
    }
    Ok(())
}

/// Reads one row of the byte-shuffled packed residual stream into
/// channel-planar words.
fn unshuffle_row<W: WideWord>(
    body: &[u8],
    width: usize,
    row: usize,
    channels: usize,
    nwords: usize,
    out: &mut [W],
) {
    let base = row * width * channels;
    for x in 0..width {
        for c in 0..channels {
            let index = base + x * channels + c;
            let mut bytes = [0u8; 8];
            for (k, b) in bytes[..W::BYTES].iter_mut().enumerate() {
                *b = body[k * nwords + index];
            }
            out[c * width + x] = W::read_le(&bytes);
        }
    }
}

/// Scalar inverse of one ordered residual row. `mode` uses the planar-predictor
/// bit layout: bit 0 requests the prefix recurrence and bit 1 adds north.
fn inverse_row_wide<W: WideWord>(
    residuals: &[W],
    mode: u8,
    prev: &mut [W],
    out_row: &mut [u8],
    channels: usize,
    channel: usize,
    sample: SampleType,
) {
    let prefix = mode & 1 != 0;
    let use_north = mode & 2 != 0;
    let mut acc = W::ZERO;
    for x in 0..residuals.len() {
        // Read north before replacing this element. Grad uses the algebraic
        // `prefix(residual) + north` form, so no northwest lookup is needed.
        let n = prev[x];
        let d = residuals[x].unzigzag();
        let mut v = if prefix {
            acc = acc.add(d);
            acc
        } else {
            d
        };
        if use_north {
            v = v.add(n);
        }
        prev[x] = v;
        let bits = v.unordered(sample);
        let pos = (x * channels + channel) * W::BYTES;
        bits.write_le(&mut out_row[pos..]);
    }
}

/// Scalar inverse of the fixed ordered W-delta row (north on column zero).
fn inverse_ordered_row_wide<W: WideWord>(
    residuals: &[W],
    prev: &mut [W],
    out_row: &mut [u8],
    channels: usize,
    channel: usize,
    sample: SampleType,
    first_row: bool,
) {
    let mut acc = W::ZERO;
    for x in 0..residuals.len() {
        let n = prev[x];
        let d = residuals[x].unzigzag();
        let pred = if x == 0 && !first_row {
            n
        } else if x == 0 {
            W::ZERO
        } else {
            acc
        };
        acc = pred.add(d);
        let v = acc;
        prev[x] = v;
        let bits = v.unordered(sample);
        let pos = (x * channels + channel) * W::BYTES;
        bits.write_le(&mut out_row[pos..]);
    }
}

#[allow(clippy::too_many_arguments)]
fn inverse_wide<W: WideWord>(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    residuals_scratch: &mut Vec<W>,
    prev_scratch: &mut Vec<W>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
    planar: bool,
) -> Result<(), Error> {
    let ch = channels.count();
    let row_words = width * ch;
    let nwords = row_words * rows;
    let (packed, body) = if planar {
        let np = pred_bytes(1, rows);
        if raw.len() != np + nwords * W::BYTES || !validate_preds(&raw[..np], 1, rows) {
            return Err(BAD_WIDE);
        }
        (&raw[..np], &raw[np..])
    } else {
        if raw.len() != nwords * W::BYTES {
            return Err(BAD_WIDE);
        }
        (&[][..], raw)
    };
    residuals_scratch.clear();
    residuals_scratch
        .try_reserve_exact(row_words)
        .map_err(|_| Error::TooLarge)?;
    residuals_scratch.resize(row_words, W::ZERO);
    prev_scratch.clear();
    prev_scratch
        .try_reserve_exact(row_words)
        .map_err(|_| Error::TooLarge)?;
    prev_scratch.resize(row_words, W::ZERO);

    for y in 0..rows {
        check_row()?;
        unshuffle_row::<W>(body, width, y, ch, nwords, residuals_scratch);
        let out_row = &mut output[y * stride..][..width * ch * W::BYTES];
        for c in 0..ch {
            let residuals = &residuals_scratch[c * width..(c + 1) * width];
            let mode = if planar { pred_at(packed, y) } else { PRED_W };
            let prev_row = &mut prev_scratch[c * width..(c + 1) * width];
            if planar {
                inverse_row_wide(residuals, mode, prev_row, out_row, ch, c, sample);
            } else {
                inverse_ordered_row_wide(residuals, prev_row, out_row, ch, c, sample, y == 0);
            }
        }
    }
    Ok(())
}

macro_rules! wide_entry {
    ($forward:ident, $inverse:ident, $word:ty, $res:ident, $prev:ident, $planar:expr) => {
        #[cfg(feature = "encode")]
        pub(crate) fn $forward(
            pixels: &[u8],
            stride: usize,
            width: usize,
            rows: usize,
            channels: Channels,
            sample: SampleType,
            out: &mut Vec<u8>,
        ) -> Result<(), Error> {
            if $planar {
                forward_planar_word::<$word>(pixels, stride, width, rows, channels, sample, out)
            } else {
                forward_ordered_word::<$word>(pixels, stride, width, rows, channels, sample, out)
            }
        }

        pub(crate) fn $inverse(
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
            inverse_wide::<$word>(
                raw,
                width,
                rows,
                channels,
                sample,
                output,
                stride,
                &mut scratch.$res,
                &mut scratch.$prev,
                check_row,
                $planar,
            )
        }
    };
}

wide_entry!(
    forward_ordered32,
    inverse_ordered32,
    u32,
    residuals32,
    prev32,
    false
);
wide_entry!(
    forward_planar32,
    inverse_planar32,
    u32,
    residuals32,
    prev32,
    true
);
wide_entry!(
    forward_ordered64,
    inverse_ordered64,
    u64,
    residuals64,
    prev64,
    false
);
wide_entry!(
    forward_planar64,
    inverse_planar64,
    u64,
    residuals64,
    prev64,
    true
);

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use alloc::vec;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed >> 12;
        *seed ^= *seed << 25;
        *seed ^= *seed >> 27;
        seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn wide_pixels(width: usize, rows: usize, channels: Channels, sample: SampleType) -> Vec<u8> {
        let ch = channels.count();
        let wb = sample.bytes();
        let mut out = Vec::with_capacity(width * rows * ch * wb);
        let mut s = 0x1234_5678_9abc_def0u64 ^ (width as u64) << 32 ^ (rows as u64) << 8;
        let edge32 = [
            0x0000_0000,
            0x8000_0000,
            0x7f80_0000,
            0xff80_0000,
            0x0000_0001,
            0x7fff_ffff,
            0xffff_ffff,
            0x7fc0_0001,
        ];
        let edge64 = [
            0x0000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x0000_0000_0000_0001,
            0x7fff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
            0x7ff8_0000_0000_0001,
        ];
        for i in 0..width * rows * ch {
            let v = rng(&mut s);
            if wb == 4 {
                let bits = if matches!(sample, SampleType::F32) && i % 5 == 0 {
                    edge32[(i / 5) & 7]
                } else {
                    v as u32
                };
                out.extend_from_slice(&bits.to_le_bytes());
            } else {
                let bits = if matches!(sample, SampleType::F64) && i % 5 == 0 {
                    edge64[(i / 5) & 7]
                } else {
                    v
                };
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn roundtrip_one(
        width: usize,
        rows: usize,
        channels: Channels,
        sample: SampleType,
        planar: bool,
    ) {
        let px = wide_pixels(width, rows, channels, sample);
        let stride = px.len() / rows;
        let mut filtered = Vec::new();
        if sample.bytes() == 4 {
            if planar {
                forward_planar32(&px, stride, width, rows, channels, sample, &mut filtered)
                    .unwrap();
            } else {
                forward_ordered32(&px, stride, width, rows, channels, sample, &mut filtered)
                    .unwrap();
            }
        } else if planar {
            forward_planar64(&px, stride, width, rows, channels, sample, &mut filtered).unwrap();
        } else {
            forward_ordered64(&px, stride, width, rows, channels, sample, &mut filtered).unwrap();
        }

        let mut out = vec![0u8; px.len()];
        let mut wide = FilterScratch::default();
        let mut check = || Ok(());
        let result = if sample.bytes() == 4 {
            if planar {
                inverse_planar32(
                    &filtered, width, rows, channels, sample, &mut out, stride, &mut wide,
                    &mut check,
                )
            } else {
                inverse_ordered32(
                    &filtered, width, rows, channels, sample, &mut out, stride, &mut wide,
                    &mut check,
                )
            }
        } else if planar {
            inverse_planar64(
                &filtered, width, rows, channels, sample, &mut out, stride, &mut wide, &mut check,
            )
        } else {
            inverse_ordered64(
                &filtered, width, rows, channels, sample, &mut out, stride, &mut wide, &mut check,
            )
        };
        result.unwrap_or_else(|e| {
            panic!("{width}x{rows} {channels:?} {sample:?} planar={planar}: {e}")
        });
        assert_eq!(
            out, px,
            "{width}x{rows} {channels:?} {sample:?} planar={planar}"
        );
    }

    #[test]
    fn wide_ordered_and_planar_roundtrip_generated_widths() {
        let widths = [1usize, 2, 3, 4, 5, 17, 31, 67, 127, 128, 129, 255, 1000];
        for &width in &widths {
            for rows in [1usize, 3] {
                for channels in [Channels::Gray, Channels::Rgb, Channels::Rgba] {
                    for sample in [
                        SampleType::U32,
                        SampleType::I32,
                        SampleType::F32,
                        SampleType::U64,
                        SampleType::I64,
                        SampleType::F64,
                    ] {
                        for planar in [false, true] {
                            roundtrip_one(width, rows, channels, sample, planar);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wide_filters_reduce_smooth_float_stream_size() {
        use super::super::super::minlz::encode::{Encoder, Level};

        fn minlz_len(enc: &mut Encoder, src: &[u8]) -> usize {
            let mut out = Vec::new();
            enc.encode_block_no_cancel(&mut out, src, Level::FastestSimd)
                .unwrap();
            out.len()
        }

        for sample in [SampleType::F32, SampleType::F64] {
            let (width, rows) = (257usize, 129usize);
            let stride = width * sample.bytes();
            let mut px = Vec::with_capacity(stride * rows);
            for y in 0..rows {
                for x in 0..width {
                    let noise = ((x * 7 + y * 11) & 255) as f64 * 0.000_01;
                    let v = 1000.0 + x as f64 * 0.031_25 + y as f64 * 0.5 + noise;
                    if sample == SampleType::F32 {
                        px.extend_from_slice(&(v as f32).to_bits().to_le_bytes());
                    } else {
                        px.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                }
            }
            let mut ordered = Vec::new();
            let mut planar = Vec::new();
            if sample == SampleType::F32 {
                forward_ordered32(
                    &px,
                    stride,
                    width,
                    rows,
                    Channels::Gray,
                    sample,
                    &mut ordered,
                )
                .unwrap();
                forward_planar32(
                    &px,
                    stride,
                    width,
                    rows,
                    Channels::Gray,
                    sample,
                    &mut planar,
                )
                .unwrap();
            } else {
                forward_ordered64(
                    &px,
                    stride,
                    width,
                    rows,
                    Channels::Gray,
                    sample,
                    &mut ordered,
                )
                .unwrap();
                forward_planar64(
                    &px,
                    stride,
                    width,
                    rows,
                    Channels::Gray,
                    sample,
                    &mut planar,
                )
                .unwrap();
            }
            let mut enc = Encoder::new();
            let raw_len = minlz_len(&mut enc, &px);
            let ordered_len = minlz_len(&mut enc, &ordered);
            let planar_len = minlz_len(&mut enc, &planar);
            eprintln!(
                "{sample:?} smooth-field MinLZ FastestSimd: raw {raw_len}, ordered {ordered_len}, planar {planar_len} of {} bytes",
                px.len()
            );
            assert!(
                ordered_len * 10 < raw_len * 9,
                "{sample:?}: ordered filter size {ordered_len} is not below 90% of raw {raw_len}"
            );
            assert!(
                planar_len * 10 < raw_len * 9,
                "{sample:?}: planar filter size {planar_len} is not below 90% of raw {raw_len}"
            );
        }
    }

    #[test]
    fn wide_planar_rejects_bad_predictor_prefix() {
        let (width, rows) = (9usize, 2usize);
        let channels = Channels::Gray;
        let sample = SampleType::F32;
        let px = wide_pixels(width, rows, channels, sample);
        let stride = px.len() / rows;
        let mut filtered = Vec::new();
        forward_planar32(&px, stride, width, rows, channels, sample, &mut filtered).unwrap();
        let np = pred_bytes(1, rows);
        assert_eq!(np, 1);

        for mutation in [PRED_N, PRED_GRAD, 0x10] {
            let mut bad = filtered.clone();
            bad[0] |= mutation;
            let mut out = vec![0u8; px.len()];
            let mut wide = FilterScratch::default();
            assert!(
                inverse_planar32(
                    &bad,
                    width,
                    rows,
                    channels,
                    sample,
                    &mut out,
                    stride,
                    &mut wide,
                    &mut || Ok(()),
                )
                .is_err(),
                "mutation {mutation:#x}"
            );
        }
    }
}
