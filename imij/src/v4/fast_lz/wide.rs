//! Ordered wide-word delta filters and planar per-row predictor variants.
//!
//! Words are ordered before prediction: unsigned words are unchanged, signed
//! words are sign-flipped, and IEEE floats use the standard total-order bit
//! map (flip every bit of negatives, flip only the sign bit of positives).
//! Residuals are wrapping differences in that ordered domain, zigzag-mapped at
//! the word width, and finally byte-shuffled in MSB-first plane order (`byte_{B-1}`
//! down to `byte_0`), matching the unified MSB-first byte-plane convention across
//! V4 Section 12. The packed word order is the raster's native channel-interleaved
//! order; planar filters prepend one predictor id per pixel row, shared by every
//! channel so the inverse can stay fused with packed output interleaving. This is
//! the 32/64-bit extension of the study harness cited by the byte-filter lane brief.

use alloc::vec::Vec;
#[cfg(feature = "encode")]
use how_far::Pulse;

use super::registry::{FilterScratch, ensure_zeroed};
use crate::{Channels, Error, SampleType};

#[cfg(feature = "encode")]
use super::super::planar_pred::{PRED_GRAD, PRED_N, PRED_NONE, PRED_W};
use super::super::planar_pred::{pred_at, pred_bytes, validate_preds};

const BAD_WIDE: Error = Error::Corrupt("V4 fast-LZ wide filter");

trait WideWord: Copy {
    const BYTES: usize;
    const ZERO: Self;
    #[cfg(feature = "encode")]
    fn read_ne(src: &[u8]) -> Self;
    #[cfg(feature = "encode")]
    fn le_bytes(self) -> [u8; 8];
    #[cfg(feature = "encode")]
    fn add(self, rhs: Self) -> Self;
    #[cfg(feature = "encode")]
    fn sub(self, rhs: Self) -> Self;
    #[cfg(feature = "encode")]
    fn zigzag(self) -> Self;
    #[cfg(feature = "encode")]
    fn signed_abs(self) -> u128;
    #[cfg(feature = "encode")]
    fn ordered(self, sample: SampleType) -> Self;
    fn planar_row<const CH: usize>(
        mode: u8,
        body: &[u8],
        row_base: usize,
        row_words: usize,
        nwords: usize,
        prev: &mut [Self],
        dst: &mut [u8],
        sample: SampleType,
    );
    fn ordered_row<const CH: usize>(
        body: &[u8],
        row_base: usize,
        row_words: usize,
        nwords: usize,
        col0_prev: &mut [Self; 4],
        dst: &mut [u8],
        sample: SampleType,
        first_row: bool,
    );
}

impl WideWord for u32 {
    const BYTES: usize = 4;
    const ZERO: Self = 0;

    #[cfg(feature = "encode")]
    #[inline]
    fn read_ne(src: &[u8]) -> Self {
        Self::from_ne_bytes(src[..4].try_into().expect("u32 word"))
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn le_bytes(self) -> [u8; 8] {
        let b = self.to_le_bytes();
        [b[0], b[1], b[2], b[3], 0, 0, 0, 0]
    }
    #[cfg(feature = "encode")]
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
    fn planar_row<const CH: usize>(
        mode: u8,
        body: &[u8],
        row_base: usize,
        row_words: usize,
        nwords: usize,
        prev: &mut [Self],
        dst: &mut [u8],
        sample: SampleType,
    ) {
        // Wire byte-plane order is MSB-first (`plane 0 = byte 3`, ..., `plane 3 = byte 0`);
        // `wide_row` expects `p[k]` to be little-endian byte `k`.
        let p: [&[u8]; 4] =
            core::array::from_fn(|k| &body[(3 - k) * nwords + row_base..][..row_words]);
        super::wide_row::planar_row32::<CH>(mode, p, prev, dst, sample);
    }
    #[inline]
    fn ordered_row<const CH: usize>(
        body: &[u8],
        row_base: usize,
        row_words: usize,
        nwords: usize,
        col0_prev: &mut [Self; 4],
        dst: &mut [u8],
        sample: SampleType,
        first_row: bool,
    ) {
        let p: [&[u8]; 4] =
            core::array::from_fn(|k| &body[(3 - k) * nwords + row_base..][..row_words]);
        super::wide_row::ordered_row32::<CH>(p, col0_prev, dst, sample, first_row);
    }
}

impl WideWord for u64 {
    const BYTES: usize = 8;
    const ZERO: Self = 0;

    #[cfg(feature = "encode")]
    #[inline]
    fn read_ne(src: &[u8]) -> Self {
        Self::from_ne_bytes(src[..8].try_into().expect("u64 word"))
    }
    #[cfg(feature = "encode")]
    #[inline]
    fn le_bytes(self) -> [u8; 8] {
        self.to_le_bytes()
    }
    #[cfg(feature = "encode")]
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
    fn planar_row<const CH: usize>(
        mode: u8,
        body: &[u8],
        row_base: usize,
        row_words: usize,
        nwords: usize,
        prev: &mut [Self],
        dst: &mut [u8],
        sample: SampleType,
    ) {
        // Wire byte-plane order is MSB-first (`plane 0 = byte 7`, ..., `plane 7 = byte 0`);
        // `wide_row` expects `p[k]` to be little-endian byte `k`.
        let p: [&[u8]; 8] =
            core::array::from_fn(|k| &body[(7 - k) * nwords + row_base..][..row_words]);
        super::wide_row::planar_row64::<CH>(mode, p, prev, dst, sample);
    }
    #[inline]
    fn ordered_row<const CH: usize>(
        body: &[u8],
        row_base: usize,
        row_words: usize,
        nwords: usize,
        col0_prev: &mut [Self; 4],
        dst: &mut [u8],
        sample: SampleType,
        first_row: bool,
    ) {
        let p: [&[u8]; 8] =
            core::array::from_fn(|k| &body[(7 - k) * nwords + row_base..][..row_words]);
        super::wide_row::ordered_row64::<CH>(p, col0_prev, dst, sample, first_row);
    }
}

#[cfg(feature = "encode")]
#[inline]
fn write_shuffled_word<W: WideWord>(out: &mut [u8], nwords: usize, index: usize, z: W) {
    let bytes = z.le_bytes();
    for (k, &b) in bytes[..W::BYTES].iter().enumerate() {
        out[(W::BYTES - 1 - k) * nwords + index] = b;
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
    let row_words = width.checked_mul(ch).ok_or(Error::TooLarge)?;
    let nwords = row_words.checked_mul(rows).ok_or(Error::TooLarge)?;
    let out_len = nwords.checked_mul(W::BYTES).ok_or(Error::TooLarge)?;
    out.clear();
    if out.capacity() < out_len {
        *out = Vec::new();
        out.try_reserve_exact(out_len)
            .map_err(|_| Error::TooLarge)?;
    }
    out.resize(out_len, 0);

    let mut prev = Vec::new();
    prev.try_reserve_exact(row_words)
        .map_err(|_| Error::TooLarge)?;
    prev.resize(row_words, W::ZERO);
    for y in 0..rows {
        let mut west = [W::ZERO; 4];
        let row = &pixels[y * stride..][..row_words * W::BYTES];
        for x in 0..width {
            for c in 0..ch {
                let index = (y * width + x) * ch + c;
                let pos = (x * ch + c) * W::BYTES;
                let ord = W::read_ne(&row[pos..]).ordered(sample);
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
    let row_words = width.checked_mul(ch).ok_or(Error::TooLarge)?;
    let nwords = row_words.checked_mul(rows).ok_or(Error::TooLarge)?;
    let np = pred_bytes(1, rows);
    let out_len = nwords
        .checked_mul(W::BYTES)
        .and_then(|n| np.checked_add(n))
        .ok_or(Error::TooLarge)?;
    out.clear();
    if out.capacity() < out_len {
        *out = Vec::new();
        out.try_reserve_exact(out_len)
            .map_err(|_| Error::TooLarge)?;
    }
    out.resize(out_len, 0);
    let (packed, body) = out.split_at_mut(np);

    let mut ids = Vec::new();
    ids.try_reserve_exact(rows).map_err(|_| Error::TooLarge)?;
    ids.resize(rows, 0u8);
    let mut cur = Vec::new();
    cur.try_reserve_exact(row_words)
        .map_err(|_| Error::TooLarge)?;
    cur.resize(row_words, W::ZERO);
    let mut prev = Vec::new();
    prev.try_reserve_exact(row_words)
        .map_err(|_| Error::TooLarge)?;
    prev.resize(row_words, W::ZERO);
    let mut residuals = Vec::new();
    residuals
        .try_reserve_exact(row_words)
        .map_err(|_| Error::TooLarge)?;
    residuals.resize(row_words, W::ZERO);
    for y in 0..rows {
        let row = &pixels[y * stride..][..row_words * W::BYTES];
        for x in 0..width {
            for c in 0..ch {
                let pos = (x * ch + c) * W::BYTES;
                cur[c * width + x] = W::read_ne(&row[pos..]).ordered(sample);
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

#[allow(clippy::too_many_arguments)]
fn inverse_wide_ordered<W: WideWord>(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let ch = channels.count();
    let row_words = width * ch;
    let nwords = row_words * rows;
    if raw.len() != nwords * W::BYTES {
        return Err(BAD_WIDE);
    }
    let mut col0_prev = [W::ZERO; 4];
    for y in 0..rows {
        check_row()?;
        let row_base = y * row_words;
        let out_row = &mut output[y * stride..][..row_words * W::BYTES];
        match ch {
            1 => W::ordered_row::<1>(
                raw,
                row_base,
                row_words,
                nwords,
                &mut col0_prev,
                out_row,
                sample,
                y == 0,
            ),
            2 => W::ordered_row::<2>(
                raw,
                row_base,
                row_words,
                nwords,
                &mut col0_prev,
                out_row,
                sample,
                y == 0,
            ),
            3 => W::ordered_row::<3>(
                raw,
                row_base,
                row_words,
                nwords,
                &mut col0_prev,
                out_row,
                sample,
                y == 0,
            ),
            4 => W::ordered_row::<4>(
                raw,
                row_base,
                row_words,
                nwords,
                &mut col0_prev,
                out_row,
                sample,
                y == 0,
            ),
            _ => unreachable!("wide filter channel count"),
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn inverse_wide_planar<W: WideWord>(
    raw: &[u8],
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    output: &mut [u8],
    stride: usize,
    prev_scratch: &mut Vec<W>,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let ch = channels.count();
    let row_words = width * ch;
    let nwords = row_words * rows;
    let np = pred_bytes(1, rows);
    if raw.len() != np + nwords * W::BYTES || !validate_preds(&raw[..np], 1, rows) {
        return Err(BAD_WIDE);
    }
    let (packed, body) = (&raw[..np], &raw[np..]);
    ensure_zeroed(prev_scratch, row_words, W::ZERO)?;

    for y in 0..rows {
        check_row()?;
        let row_base = y * row_words;
        let out_row = &mut output[y * stride..][..row_words * W::BYTES];
        let mode = pred_at(packed, y);
        match ch {
            1 => W::planar_row::<1>(
                mode,
                body,
                row_base,
                row_words,
                nwords,
                prev_scratch,
                out_row,
                sample,
            ),
            2 => W::planar_row::<2>(
                mode,
                body,
                row_base,
                row_words,
                nwords,
                prev_scratch,
                out_row,
                sample,
            ),
            3 => W::planar_row::<3>(
                mode,
                body,
                row_base,
                row_words,
                nwords,
                prev_scratch,
                out_row,
                sample,
            ),
            4 => W::planar_row::<4>(
                mode,
                body,
                row_base,
                row_words,
                nwords,
                prev_scratch,
                out_row,
                sample,
            ),
            _ => unreachable!("wide filter channel count"),
        }
    }
    Ok(())
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_ordered_wide(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    match sample.bytes() {
        4 => forward_ordered_word::<u32>(pixels, stride, width, rows, channels, sample, out),
        8 => forward_ordered_word::<u64>(pixels, stride, width, rows, channels, sample, out),
        _ => Err(Error::InvalidInput("V4 fast-LZ wide filter sample")),
    }
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_planar_wide(
    pixels: &[u8],
    stride: usize,
    width: usize,
    rows: usize,
    channels: Channels,
    sample: SampleType,
    out: &mut Vec<u8>,
    _pulse: &dyn Pulse,
) -> Result<(), Error> {
    match sample.bytes() {
        4 => forward_planar_word::<u32>(pixels, stride, width, rows, channels, sample, out),
        8 => forward_planar_word::<u64>(pixels, stride, width, rows, channels, sample, out),
        _ => Err(Error::InvalidInput("V4 fast-LZ wide filter sample")),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inverse_ordered_wide(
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
    match sample.bytes() {
        4 => inverse_wide_ordered::<u32>(
            raw, width, rows, channels, sample, output, stride, check_row,
        ),
        8 => inverse_wide_ordered::<u64>(
            raw, width, rows, channels, sample, output, stride, check_row,
        ),
        _ => Err(BAD_WIDE),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inverse_planar_wide(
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
    match sample.bytes() {
        4 => inverse_wide_planar::<u32>(
            raw,
            width,
            rows,
            channels,
            sample,
            output,
            stride,
            &mut scratch.prev32,
            check_row,
        ),
        8 => inverse_wide_planar::<u64>(
            raw,
            width,
            rows,
            channels,
            sample,
            output,
            stride,
            &mut scratch.prev64,
            check_row,
        ),
        _ => Err(BAD_WIDE),
    }
}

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
                out.extend_from_slice(&bits.to_ne_bytes());
            } else {
                let bits = if matches!(sample, SampleType::F64) && i % 5 == 0 {
                    edge64[(i / 5) & 7]
                } else {
                    v
                };
                out.extend_from_slice(&bits.to_ne_bytes());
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
        if planar {
            forward_planar_wide(
                &px,
                stride,
                width,
                rows,
                channels,
                sample,
                &mut filtered,
                &how_far::NoPulse,
            )
            .unwrap();
        } else {
            forward_ordered_wide(
                &px,
                stride,
                width,
                rows,
                channels,
                sample,
                &mut filtered,
                &how_far::NoPulse,
            )
            .unwrap();
        }

        let mut out = vec![0u8; px.len()];
        let mut wide = FilterScratch::default();
        let mut check = || Ok(());
        let result = if planar {
            inverse_planar_wide(
                &filtered, width, rows, channels, sample, &mut out, stride, &mut wide, &mut check,
            )
        } else {
            inverse_ordered_wide(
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
                        px.extend_from_slice(&(v as f32).to_bits().to_ne_bytes());
                    } else {
                        px.extend_from_slice(&v.to_bits().to_ne_bytes());
                    }
                }
            }
            let mut ordered = Vec::new();
            let mut planar = Vec::new();
            forward_ordered_wide(
                &px,
                stride,
                width,
                rows,
                Channels::Gray,
                sample,
                &mut ordered,
                &how_far::NoPulse,
            )
            .unwrap();
            forward_planar_wide(
                &px,
                stride,
                width,
                rows,
                Channels::Gray,
                sample,
                &mut planar,
                &how_far::NoPulse,
            )
            .unwrap();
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
        forward_planar_wide(
            &px,
            stride,
            width,
            rows,
            channels,
            sample,
            &mut filtered,
            &how_far::NoPulse,
        )
        .unwrap();
        let np = pred_bytes(1, rows);
        assert_eq!(np, 1);

        for mutation in [PRED_N, PRED_GRAD, 0x10] {
            let mut bad = filtered.clone();
            bad[0] |= mutation;
            let mut out = vec![0u8; px.len()];
            let mut wide = FilterScratch::default();
            assert!(
                inverse_planar_wide(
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
