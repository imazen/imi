use super::super::PredSet;
use super::pixels::Sample;
use super::wire::{self, Coded};
use super::*;
use crate::ByteReader;
use crate::adapt_color::{AdaptWeights, DECOR_ADAPT_PIX};
use crate::predict::P_W;
use crate::rans::renorm_one;

#[derive(Default)]
struct Plane<T> {
    table: Vec<u32>,
    residuals: Vec<[T; LANES]>,
    contexts: Vec<[u16; LANES]>,
    north: Vec<[T; LANES]>,
    current: Vec<[T; LANES]>,
}

impl<T> Plane<T> {
    fn retained_bytes(&self) -> usize {
        let t = core::mem::size_of::<[T; LANES]>();
        self.table
            .capacity()
            .saturating_mul(4)
            .saturating_add(self.residuals.capacity().saturating_mul(t))
            .saturating_add(
                self.contexts
                    .capacity()
                    .saturating_mul(core::mem::size_of::<[u16; LANES]>()),
            )
            .saturating_add(self.north.capacity().saturating_mul(t))
            .saturating_add(self.current.capacity().saturating_mul(t))
    }
}

/// Reused by the numeric driver for groups with the same geometry.
#[derive(Default)]
pub(crate) struct Scratch {
    narrow: [Plane<u8>; 4],
    wide: [Plane<u16>; 4],
}

impl Scratch {
    pub(crate) fn retained_bytes(&self) -> usize {
        let mut total = 0usize;
        for p in &self.narrow {
            total = total.saturating_add(p.retained_bytes());
        }
        for p in &self.wide {
            total = total.saturating_add(p.retained_bytes());
        }
        total
    }
}

#[derive(Clone, Copy)]
struct Layout {
    width: usize,
    rows: usize,
    channels_enum: Channels,
    channels: usize,
    is_f16: bool,
    const_alpha: Option<u16>,
    stride: usize,
    adaptive_allowed: bool,
    allow_const_slot: bool,
}

#[allow(clippy::large_enum_variant)]
enum Slot<'a> {
    Const,
    Coded(Coded<'a>),
}

#[cfg(any(test, feature = "__fuzz"))]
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
    allow_const_slot: bool,
    check_row: &dyn Fn() -> Result<(), Error>,
) -> Result<(), Error> {
    let mut r = ByteReader::new(bytes);
    decode_group_after_select(
        (width, rows),
        channels,
        sample,
        None,
        &mut r,
        output,
        stride,
        scratch,
        adaptive_allowed,
        allow_const_slot,
        check_row,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_group_after_select(
    (width, rows): (usize, usize),
    channels: Channels,
    sample: SampleType,
    const_alpha: Option<u16>,
    reader: &mut ByteReader<'_>,
    output: &mut [u8],
    stride: usize,
    scratch: &mut Scratch,
    adaptive_allowed: bool,
    allow_const_slot: bool,
    check_row: &dyn Fn() -> Result<(), Error>,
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
        is_f16: sample == SampleType::F16,
        const_alpha,
        stride,
        adaptive_allowed,
        allow_const_slot,
    };
    if bps == 1 {
        decode(shape, reader, output, &mut scratch.narrow, check_row)
    } else {
        decode(shape, reader, output, &mut scratch.wide, check_row)
    }
}

fn decode<T: Sample>(
    shape: Layout,
    reader: &mut ByteReader<'_>,
    output: &mut [u8],
    planes: &mut [Plane<T>; 4],
    check_row: &dyn Fn() -> Result<(), Error>,
) -> Result<(), Error> {
    let Layout {
        width,
        rows,
        channels_enum,
        stride,
        channels,
        is_f16,
        const_alpha,
        adaptive_allowed,
        allow_const_slot,
    } = shape;
    let (steps, widths, active) = lane_widths(width);

    // 2. decor & 3. optional adapt_weights (Section 2.6)
    let decor = reader.u8()?;
    let adapt = match decor {
        0 => None,
        SUB_GREEN if channels >= 3 => None,
        DECOR_ADAPT_PIX if channels >= 3 && !T::WIDE => {
            if !adaptive_allowed {
                return Err(Error::Corrupt(
                    "adaptive color stripe without the feature adaptive_color",
                ));
            }
            Some(AdaptWeights::read_from(reader, active)?)
        }
        _ => return Err(BAD),
    };

    // 4. Per-slot: optional slot_mode (when allow_const_slot), then for coded slots:
    //    4a. predictors (4-bit canonical Nctx5 nibbles for rows 1..rows),
    //    4b. inline frequency tables (capped <= 16 KiB/group), 4c. 16-lane rANS stream.
    let pred_bytes = rows.saturating_sub(1).div_ceil(2);
    let samples = rows * steps * LANES;
    let mut pred_slices: [&[u8]; 4] = [&[]; 4];
    let mut slots: [Slot<'_>; 4] = core::array::from_fn(|_| Slot::Const);
    let mut is_coded = [false; 4];
    let mut inline_tbl_bytes = 0usize;

    let coded_slots = if channels == 4 && const_alpha.is_some() {
        3
    } else {
        channels
    };
    if let Some(a) = const_alpha
        && channels == 4
    {
        let val = T::from_u16(a);
        let plane = &mut planes[3];
        resize(&mut plane.current, steps, [val; LANES])?;
        plane.current.fill([val; LANES]);
    }
    for s in 0..coded_slots {
        let coded_slot = if allow_const_slot {
            match reader.u8()? {
                0 => {
                    let val = if T::WIDE {
                        T::from_u16(reader.u16()?)
                    } else {
                        T::from_u16(u16::from(reader.u8()?))
                    };
                    let plane = &mut planes[s];
                    resize(&mut plane.current, steps, [val; LANES])?;
                    plane.current.fill([val; LANES]);
                    slots[s] = Slot::Const;
                    false
                }
                1 => true,
                _ => return Err(BAD),
            }
        } else {
            true
        };
        if !coded_slot {
            continue;
        }
        is_coded[s] = true;
        if pred_bytes > 0 {
            let pb = reader.bytes(pred_bytes)?;
            if (rows - 1) & 1 != 0 && (pb[pred_bytes - 1] & 0xf0) != 0 {
                return Err(BAD);
            }
            for y in 1..rows {
                let idx = y - 1;
                let nib = if idx & 1 == 0 {
                    pb[idx >> 1] & 0x0f
                } else {
                    pb[idx >> 1] >> 4
                };
                if !PredSet::Nctx5.admits(nib, false) {
                    return Err(BAD);
                }
            }
            pred_slices[s] = pb;
        }
        let plane = &mut planes[s];
        slots[s] = Slot::Coded(wire::read_slot_stream(
            reader,
            T::WIDE,
            samples,
            &mut plane.table,
            &mut inline_tbl_bytes,
        )?);
        resize(&mut plane.north, steps, [T::default(); LANES])?;
        resize(&mut plane.current, steps, [T::default(); LANES])?;
        resize(&mut plane.residuals, steps, [T::default(); LANES])?;
        resize(&mut plane.contexts, steps, [0; LANES])?;
        plane.contexts.fill([0; LANES]);
    }
    if reader.remaining() != 0 {
        return Err(BAD);
    }

    let rgb_coded = channels >= 3 && is_coded[0] && is_coded[1] && is_coded[2];
    let rgba_coded = channels == 4 && rgb_coded && is_coded[3];
    let bps = core::mem::size_of::<T>();
    let row_bytes = width * channels * bps;
    for y in 0..rows {
        check_row()?;
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let rgb_entropy_decoded =
            if rgb_coded && let [Slot::Coded(a), Slot::Coded(b), Slot::Coded(c), _] = &mut slots {
                let [pa, pb, pc, _] = &mut *planes;
                simd::decode_rgb([(a, pa), (b, pb), (c, pc)].map(|(coded, plane)| {
                    simd::EntropyRow {
                        coded,
                        table: plane.table.as_slice().try_into().unwrap(),
                        ctx: &plane.contexts,
                        dst: &mut plane.residuals,
                    }
                }))?
            } else {
                false
            };
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        let rgb_entropy_decoded = false;

        if rgb_entropy_decoded {
            if y + 1 < rows {
                simd::contexts(&planes[0].residuals, &mut planes[0].contexts);
                simd::contexts(&planes[1].residuals, &mut planes[1].contexts);
                simd::contexts(&planes[2].residuals, &mut planes[2].contexts);
            }
            if channels == 4
                && let Slot::Coded(coded) = &mut slots[3]
            {
                let plane = &mut planes[3];
                simd::decode_row(coded, &plane.table, &plane.contexts, &mut plane.residuals)?;
                if y + 1 < rows {
                    simd::contexts(&plane.residuals, &mut plane.contexts);
                }
            }
        } else {
            for (slot, plane) in slots[..channels].iter_mut().zip(&mut planes[..channels]) {
                if let Slot::Coded(coded) = slot {
                    simd::decode_row(coded, &plane.table, &plane.contexts, &mut plane.residuals)?;
                    if y + 1 < rows {
                        simd::contexts(&plane.residuals, &mut plane.contexts);
                    }
                }
            }
        }

        let dst_row = &mut output[y * stride..][..row_bytes];
        if !T::WIDE {
            if rgba_coded {
                let [p0, p1, p2, p3] = &mut *planes;
                crate::predict::unpredict_rgba_u8::<false>(
                    [
                        pred_id(&pred_slices, 0, y),
                        pred_id(&pred_slices, 1, y),
                        pred_id(&pred_slices, 2, y),
                        pred_id(&pred_slices, 3, y),
                    ],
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
            } else if rgb_coded {
                let [p0, p1, p2, _] = &mut *planes;
                crate::predict::unpredict_rgb_u8::<false>(
                    [
                        pred_id(&pred_slices, 0, y),
                        pred_id(&pred_slices, 1, y),
                        pred_id(&pred_slices, 2, y),
                    ],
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
            } else {
                unpredict_coded_slots_u8(
                    &mut planes[..channels],
                    &is_coded,
                    &pred_slices,
                    steps,
                    y,
                    &widths,
                );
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
            if rgba_coded {
                let [p0, p1, p2, p3] = &mut *planes;
                crate::predict::unpredict_rgba_u16::<true>(
                    [
                        pred_id(&pred_slices, 0, y),
                        pred_id(&pred_slices, 1, y),
                        pred_id(&pred_slices, 2, y),
                        pred_id(&pred_slices, 3, y),
                    ],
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
            } else if rgb_coded {
                let [p0, p1, p2, _] = &mut *planes;
                crate::predict::unpredict_rgb_u16::<true>(
                    [
                        pred_id(&pred_slices, 0, y),
                        pred_id(&pred_slices, 1, y),
                        pred_id(&pred_slices, 2, y),
                    ],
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
            } else {
                unpredict_coded_slots_u16(
                    &mut planes[..channels],
                    &is_coded,
                    &pred_slices,
                    steps,
                    y,
                    &widths,
                );
            }
            write_row_u16(&planes[..channels], decor, is_f16, &widths, dst_row);
        }

        if rgb_coded && channels == 3 {
            core::mem::swap(&mut planes[0].north, &mut planes[0].current);
            core::mem::swap(&mut planes[1].north, &mut planes[1].current);
            core::mem::swap(&mut planes[2].north, &mut planes[2].current);
        } else {
            for (s, plane) in planes[..channels].iter_mut().enumerate() {
                if is_coded[s] {
                    core::mem::swap(&mut plane.north, &mut plane.current);
                }
            }
        }
    }
    for slot in &slots[..channels] {
        if let Slot::Coded(coded) = slot {
            coded.finish()?;
        }
    }
    Ok(())
}

#[inline(always)]
fn pred_id(pred_slices: &[&[u8]; 4], ch: usize, y: usize) -> u8 {
    if y == 0 {
        P_W
    } else {
        let idx = y - 1;
        let b = pred_slices[ch][idx >> 1];
        if idx & 1 == 0 { b & 0x0f } else { b >> 4 }
    }
}

#[inline(never)]
fn unpredict_coded_slots_u8<T: Sample>(
    planes: &mut [Plane<T>],
    is_coded: &[bool; 4],
    pred_slices: &[&[u8]; 4],
    steps: usize,
    y: usize,
    widths: &[u32; LANES],
) {
    for (s, plane) in planes.iter_mut().enumerate() {
        if is_coded[s] {
            crate::predict::unpredict_row_u8::<false>(
                pred_id(pred_slices, s, y),
                steps,
                y,
                widths,
                bytemuck::cast_slice(&plane.residuals),
                bytemuck::cast_slice(&plane.north),
                bytemuck::cast_slice_mut(&mut plane.current),
            );
        }
    }
}

#[inline(never)]
fn unpredict_coded_slots_u16<T: Sample>(
    planes: &mut [Plane<T>],
    is_coded: &[bool; 4],
    pred_slices: &[&[u8]; 4],
    steps: usize,
    y: usize,
    widths: &[u32; LANES],
) {
    for (s, plane) in planes.iter_mut().enumerate() {
        if is_coded[s] {
            crate::predict::unpredict_row_u16::<true>(
                pred_id(pred_slices, s, y),
                steps,
                y,
                widths,
                bytemuck::cast_slice(&plane.residuals),
                bytemuck::cast_slice(&plane.north),
                bytemuck::cast_slice_mut(&mut plane.current),
            );
        }
    }
}

fn write_row_u16<T: Sample>(
    planes: &[Plane<T>],
    decor: u8,
    is_f16: bool,
    widths: &[u32; LANES],
    dst: &mut [u8],
) {
    let bps = core::mem::size_of::<T>();
    let n = planes.len();
    if !is_f16
        && n == 3
        && (decor == 0 || decor == SUB_GREEN)
        && simd::write_rgb16_row(
            [
                bytemuck::cast_slice(&planes[0].current),
                bytemuck::cast_slice(&planes[1].current),
                bytemuck::cast_slice(&planes[2].current),
            ],
            decor == SUB_GREEN,
            widths,
            dst,
        )
    {
        return;
    }
    let unorder = |v: T| {
        if is_f16 {
            T::from_u16(crate::mapping::f16_order(v.to_u16()))
        } else {
            v
        }
    };
    let steps = planes[0].current.len();
    let mut offset = 0;
    for (lane, &width) in widths.iter().enumerate() {
        let width = width as usize;
        for x in 0..width {
            let g = planes[0].current[x][lane];
            let px = &mut dst[offset..offset + n * bps];
            if n == 1 {
                unorder(g).write(px);
            } else {
                let (r, b) = if decor == SUB_GREEN {
                    (
                        planes[1].current[x][lane].add(g),
                        planes[2].current[x][lane].add(g),
                    )
                } else {
                    (planes[1].current[x][lane], planes[2].current[x][lane])
                };
                unorder(r).write(px);
                unorder(g).write(&mut px[bps..]);
                unorder(b).write(&mut px[2 * bps..]);
                if n == 4 {
                    unorder(planes[3].current[x][lane]).write(&mut px[3 * bps..]);
                }
            }
            offset += n * bps;
        }
        debug_assert!(width <= steps);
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
