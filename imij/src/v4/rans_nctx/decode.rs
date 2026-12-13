use super::pixels::{self, Sample};
use super::wire::{self, Channel, Coded};
use super::*;
use crate::ByteReader;
use crate::adapt_color::{AdaptWeights, DECOR_ADAPT_PIX};
use crate::rans::renorm_one;

#[derive(Default)]
struct Plane<T> {
    table: Vec<u32>,
    residuals: Vec<[T; LANES]>,
    contexts: Vec<[u16; LANES]>,
    north: Vec<[T; LANES]>,
    current: Vec<[T; LANES]>,
}

/// Reused by the numeric driver for groups with the same geometry.
#[derive(Default)]
pub(crate) struct Scratch {
    narrow: [Plane<u8>; 4],
    wide: [Plane<u16>; 4],
}

#[derive(Clone, Copy)]
struct Layout {
    width: usize,
    rows: usize,
    channels_enum: Channels,
    channels: usize,
    stride: usize,
    adaptive_allowed: bool,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_group(
    (width, rows): (usize, usize),
    channels: Channels,
    sample: SampleType,
    bytes: &[u8],
    output: &mut [u8],
    stride: usize,
    scratch: &mut Scratch,
    adaptive_allowed: bool,
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    if !supports_format(channels, sample) {
        return Err(BAD);
    }
    let channels_enum = channels;
    let channels = channels.count();
    let bps = sample.bytes();
    execution_cost(width as u128, rows as u128, channels, bps)?;
    let row_bytes = width * channels * bps;
    let extent = (rows - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(row_bytes))
        .ok_or(BAD)?;
    if stride < row_bytes || output.len() < extent {
        return Err(BAD);
    }
    let shape = Layout {
        width,
        rows,
        channels_enum,
        channels,
        stride,
        adaptive_allowed,
    };
    if bps == 1 {
        decode(shape, bytes, output, &mut scratch.narrow, check_row)
    } else {
        decode(shape, bytes, output, &mut scratch.wide, check_row)
    }
}

fn decode<T: Sample>(
    shape: Layout,
    bytes: &[u8],
    output: &mut [u8],
    planes: &mut [Plane<T>; 4],
    check_row: &mut dyn FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let Layout {
        width,
        rows,
        channels_enum,
        stride,
        channels,
        adaptive_allowed,
    } = shape;
    let (steps, widths, active) = lane_widths(width);
    let mut reader = ByteReader::new(bytes);
    let nbits = 3 * rows * channels;
    let predictors = reader.bytes(nbits.div_ceil(8))?;
    if !nbits.is_multiple_of(8) && predictors[predictors.len() - 1] >> (nbits % 8) != 0 {
        return Err(BAD);
    }
    for ch in 0..channels {
        if predictor(predictors, ch * rows) != pixels::W {
            return Err(BAD);
        }
        for y in 1..rows {
            if predictor(predictors, ch * rows + y) > pixels::CLAMPED {
                return Err(BAD);
            }
        }
    }
    let decor = reader.u8()?;
    let adapt = match decor {
        0 if channels == 1 => None,
        SUB_GREEN if channels >= 3 => None,
        DECOR_ADAPT_PIX if adaptive_allowed && channels >= 3 && !T::WIDE => {
            Some(AdaptWeights::read_from(&mut reader, active)?)
        }
        _ => return Err(BAD),
    };
    let samples = rows * steps * LANES;
    let mut streams = core::array::from_fn::<_, 4, _>(|_| Channel::Const(0));
    for (stream, plane) in streams[..channels].iter_mut().zip(&mut planes[..channels]) {
        *stream = wire::channel(&mut reader, T::WIDE, samples, &mut plane.table)?;
        resize(&mut plane.north, steps, [T::default(); LANES])?;
        resize(&mut plane.current, steps, [T::default(); LANES])?;
        resize(&mut plane.residuals, steps, [T::default(); LANES])?;
        if let Channel::Coded(_) = stream {
            resize(&mut plane.contexts, steps, [0; LANES])?;
            plane.contexts.fill([0; LANES]);
        }
    }
    if reader.remaining() != 0 {
        return Err(BAD);
    }
    let bps = core::mem::size_of::<T>();
    let row_bytes = width * channels * bps;
    for y in 0..rows {
        check_row()?;
        #[cfg(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", feature = "avx512")
        ))]
        let entropy_decoded = if channels == 3
            && let [Channel::Coded(a), Channel::Coded(b), Channel::Coded(c), _] = &mut streams
        {
            let [pa, pb, pc, _] = &mut *planes;
            simd::decode_rgb(
                [(a, pa), (b, pb), (c, pc)].map(|(coded, plane)| simd::EntropyRow {
                    coded,
                    table: plane.table.as_slice().try_into().unwrap(),
                    ctx: &plane.contexts,
                    dst: &mut plane.residuals,
                }),
            )?
        } else {
            false
        };
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", feature = "avx512")
        )))]
        let entropy_decoded = false;

        for (stream, plane) in streams[..channels].iter_mut().zip(&mut planes[..channels]) {
            match stream {
                Channel::Const(value) => plane.residuals.fill([T::from_u16(*value); LANES]),
                Channel::Coded(coded) => {
                    if !entropy_decoded {
                        simd::decode_row(
                            coded,
                            &plane.table,
                            &plane.contexts,
                            &mut plane.residuals,
                        )?;
                    }
                    if y + 1 < rows {
                        simd::contexts(&plane.residuals, &mut plane.contexts);
                    }
                }
            }
        }

        let dst_row = &mut output[y * stride..][..row_bytes];
        if !T::WIDE {
            let p_id = |ch: usize| pixels::to_predict_id(predictor(predictors, ch * rows + y));
            match channels {
                1 => {
                    let p0 = &mut planes[0];
                    crate::predict::unpredict_row_u8::<false>(
                        p_id(0),
                        steps,
                        y,
                        &widths,
                        bytemuck::cast_slice(&p0.residuals),
                        bytemuck::cast_slice(&p0.north),
                        bytemuck::cast_slice_mut(&mut p0.current),
                    );
                }
                3 => {
                    let [p0, p1, p2, _] = &mut *planes;
                    crate::predict::unpredict_rgb_u8::<false>(
                        [p_id(0), p_id(1), p_id(2)],
                        steps,
                        y,
                        &widths,
                        [
                            bytemuck::cast_slice(&p0.residuals),
                            bytemuck::cast_slice(&p1.residuals),
                            bytemuck::cast_slice(&p2.residuals),
                        ],
                        [
                            bytemuck::cast_slice(&p0.north),
                            bytemuck::cast_slice(&p1.north),
                            bytemuck::cast_slice(&p2.north),
                        ],
                        [
                            bytemuck::cast_slice_mut(&mut p0.current),
                            bytemuck::cast_slice_mut(&mut p1.current),
                            bytemuck::cast_slice_mut(&mut p2.current),
                        ],
                    );
                }
                _ => {
                    let [p0, p1, p2, p3] = &mut *planes;
                    crate::predict::unpredict_rgba_u8::<false>(
                        [p_id(0), p_id(1), p_id(2), p_id(3)],
                        steps,
                        y,
                        &widths,
                        [
                            bytemuck::cast_slice(&p0.residuals),
                            bytemuck::cast_slice(&p1.residuals),
                            bytemuck::cast_slice(&p2.residuals),
                            bytemuck::cast_slice(&p3.residuals),
                        ],
                        [
                            bytemuck::cast_slice(&p0.north),
                            bytemuck::cast_slice(&p1.north),
                            bytemuck::cast_slice(&p2.north),
                            bytemuck::cast_slice(&p3.north),
                        ],
                        [
                            bytemuck::cast_slice_mut(&mut p0.current),
                            bytemuck::cast_slice_mut(&mut p1.current),
                            bytemuck::cast_slice_mut(&mut p2.current),
                            bytemuck::cast_slice_mut(&mut p3.current),
                        ],
                    );
                }
            }
            let c0: &[[u8; LANES]] = bytemuck::cast_slice(&planes[0].current);
            let c1: &[[u8; LANES]] = if channels >= 3 {
                bytemuck::cast_slice(&planes[1].current)
            } else {
                c0
            };
            let c2: &[[u8; LANES]] = if channels >= 3 {
                bytemuck::cast_slice(&planes[2].current)
            } else {
                c0
            };
            let c3: &[[u8; LANES]] = if channels == 4 {
                bytemuck::cast_slice(&planes[3].current)
            } else {
                c0
            };
            crate::predict::write_row_u8(
                channels_enum,
                [c0, c1, c2, c3],
                decor,
                adapt.as_ref(),
                &widths,
                active,
                steps,
                dst_row,
            )?;
        } else {
            let p_id = |ch: usize| pixels::to_predict_id(predictor(predictors, ch * rows + y));
            match channels {
                1 => {
                    let p0 = &mut planes[0];
                    crate::predict::unpredict_row_u16::<true>(
                        p_id(0),
                        steps,
                        y,
                        &widths,
                        bytemuck::cast_slice(&p0.residuals),
                        bytemuck::cast_slice(&p0.north),
                        bytemuck::cast_slice_mut(&mut p0.current),
                    );
                }
                3 => {
                    let [p0, p1, p2, _] = &mut *planes;
                    crate::predict::unpredict_rgb_u16::<true>(
                        [p_id(0), p_id(1), p_id(2)],
                        steps,
                        y,
                        &widths,
                        [
                            bytemuck::cast_slice(&p0.residuals),
                            bytemuck::cast_slice(&p1.residuals),
                            bytemuck::cast_slice(&p2.residuals),
                        ],
                        [
                            bytemuck::cast_slice(&p0.north),
                            bytemuck::cast_slice(&p1.north),
                            bytemuck::cast_slice(&p2.north),
                        ],
                        [
                            bytemuck::cast_slice_mut(&mut p0.current),
                            bytemuck::cast_slice_mut(&mut p1.current),
                            bytemuck::cast_slice_mut(&mut p2.current),
                        ],
                    );
                }
                _ => {
                    let [p0, p1, p2, p3] = &mut *planes;
                    crate::predict::unpredict_rgba_u16::<true>(
                        [p_id(0), p_id(1), p_id(2), p_id(3)],
                        steps,
                        y,
                        &widths,
                        [
                            bytemuck::cast_slice(&p0.residuals),
                            bytemuck::cast_slice(&p1.residuals),
                            bytemuck::cast_slice(&p2.residuals),
                            bytemuck::cast_slice(&p3.residuals),
                        ],
                        [
                            bytemuck::cast_slice(&p0.north),
                            bytemuck::cast_slice(&p1.north),
                            bytemuck::cast_slice(&p2.north),
                            bytemuck::cast_slice(&p3.north),
                        ],
                        [
                            bytemuck::cast_slice_mut(&mut p0.current),
                            bytemuck::cast_slice_mut(&mut p1.current),
                            bytemuck::cast_slice_mut(&mut p2.current),
                            bytemuck::cast_slice_mut(&mut p3.current),
                        ],
                    );
                }
            }
            write_row_u16(&planes[..channels], &widths, dst_row);
        }

        for plane in &mut planes[..channels] {
            core::mem::swap(&mut plane.north, &mut plane.current);
        }
    }
    for stream in &streams[..channels] {
        if let Channel::Coded(coded) = stream {
            coded.finish()?;
        }
    }
    Ok(())
}

fn write_row_u16<T: Sample>(planes: &[Plane<T>], widths: &[u32; LANES], dst: &mut [u8]) {
    let bps = core::mem::size_of::<T>();
    let n = planes.len();
    if n == 3
        && simd::write_rgb16_row(
            [
                bytemuck::cast_slice(&planes[0].current),
                bytemuck::cast_slice(&planes[1].current),
                bytemuck::cast_slice(&planes[2].current),
            ],
            widths,
            dst,
        )
    {
        return;
    }
    let steps = planes[0].current.len();
    let mut offset = 0;
    for (lane, &width) in widths.iter().enumerate() {
        let width = width as usize;
        for x in 0..width {
            let g = planes[0].current[x][lane];
            let px = &mut dst[offset..offset + n * bps];
            if n == 1 {
                g.write(px);
            } else {
                let r = planes[1].current[x][lane].add(g);
                let b = planes[2].current[x][lane].add(g);
                r.write(px);
                g.write(&mut px[bps..]);
                b.write(&mut px[2 * bps..]);
                if n == 4 {
                    planes[3].current[x][lane].write(&mut px[3 * bps..]);
                }
            }
            offset += n * bps;
        }
        debug_assert!(width <= steps);
    }
}

#[inline]
pub(super) fn predictor(bytes: &[u8], index: usize) -> u8 {
    let bit = index * 3;
    let shift = bit % 8;
    let pos = bit / 8;
    let low = bytes[pos] >> shift;
    if shift <= 5 {
        low & 7
    } else {
        (low | (bytes[pos + 1] << (8 - shift))) & 7
    }
}

pub(super) fn scalar<T: Sample>(
    coded: &mut Coded<'_>,
    table: &[u32],
    ctx: &[[u16; LANES]],
    dst: &mut [[T; LANES]],
) -> Result<(), Error> {
    let mut states = coded.states;
    let mut wp = coded.wp;
    let words = &coded.words;
    for (dst, ctx) in dst.iter_mut().zip(ctx) {
        let mut symbols = [0; LANES];
        for lane in 0..LANES {
            let x = states[lane];
            let e = table[usize::from(ctx[lane]) | (x as usize & (SCALE - 1))];
            if (e & MISSING_ENTRY) != 0 {
                return Err(BAD);
            }
            let mut next = ((e & 1023) + 1) * (x >> SCALE_BITS) + ((e >> 10) & 1023);
            renorm_one(&mut next, &mut wp, words);
            states[lane] = next;
            symbols[lane] = if T::WIDE { (e >> 20) & 63 } else { e >> 20 };
        }
        for lane in 0..LANES {
            let value = if T::WIDE {
                let (base, bits) = wire::token_parts(symbols[lane]);
                let mut next = states[lane];
                let extra = next & ((1 << bits) - 1);
                next >>= bits;
                renorm_one(&mut next, &mut wp, words);
                states[lane] = next;
                base + extra as u16
            } else {
                symbols[lane] as u16
            };
            dst[lane] = T::from_u16(value);
        }
    }
    if wp > words.len {
        return Err(BAD);
    }
    coded.states = states;
    coded.wp = wp;
    Ok(())
}
