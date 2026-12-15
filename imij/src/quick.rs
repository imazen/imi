//! Exact sample-word packet units. The container supplies geometry and sample meaning.
pub(crate) mod pixels;
mod planes;
#[cfg(feature = "encode")]
use crate::Metadata;
use crate::{Error, ImageInfo};
#[cfg(feature = "encode")]
use alloc::vec::Vec;
#[cfg(feature = "encode")]
use how_far::{Complete, PhaseSpec, ProgressExt, Pulse, Stages, Total};

/// Exact preprocessing policy for quick-pixel units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuickBitSmarts {
    /// Preserve the original sample-word packet/raw choices without bit analysis.
    #[default]
    Off,
    /// Remove constant byte/bit positions and densely pack varying bits.
    Packed,
    /// Also try pixel packets on byte planes and their compacted values.
    Packets,
}

/// Low analysis-cost lossless encoding with independent raw or pixel-packet units.
/// The sample bits, channel identity and alpha interpretation are unchanged.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
#[cfg(feature = "encode")]
pub(crate) struct QuickConfig {
    /// Rows per independent unit (default 64).
    pub stripe_rows: u32,
    /// Columns per unit; zero means the full width.
    pub column_groups: u32,
    /// Maximum encoder workers. Without a thread host, encoding is serial.
    pub threads: usize,
    /// Add the normal IMI encoded-file checksum.
    pub checksum: bool,
    /// The checksum's digest algorithm.
    pub hash: crate::HashAlgorithm,
    /// Optional exact bit analysis; defaults to [`QuickBitSmarts::Off`].
    pub bit_smarts: QuickBitSmarts,
}
#[cfg(feature = "encode")]
impl Default for QuickConfig {
    fn default() -> Self {
        Self {
            stripe_rows: 64,
            column_groups: 0,
            threads: 1,
            checksum: false,
            hash: crate::HashAlgorithm::DEFAULT,
            bit_smarts: QuickBitSmarts::Off,
        }
    }
}

pub(crate) fn shape(info: &ImageInfo, width: usize, height: usize) -> pixels::Shape {
    pixels::Shape {
        width,
        height,
        channels: info.channels.count(),
        bytes: info.sample.bytes(),
    }
}

#[cfg(feature = "encode")]
pub(crate) fn encode_v4_with_progress(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &QuickConfig,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    Stages::new(
        pulse,
        &[
            PhaseSpec::new("quick units", 1, Total::Unknown),
            PhaseSpec::new("index and checksum", 1, Total::Unknown),
        ],
    )
    .complete_with(|stages| {
        let (hs, gw, ng, units) = stages.run(|p| encode_units(pixels, stride, info, cfg, p))?;
        stages.run(|p| {
            emit_v4(
                info,
                meta,
                cfg,
                hs,
                gw,
                ng,
                &units,
                cfg.checksum.then_some(cfg.hash),
                p,
            )
        })
    })
}

#[cfg(feature = "encode")]
pub(crate) fn encode_v4_frame(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &QuickConfig,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let (hs, gw, ng, units) = encode_units(pixels, stride, info, cfg, pulse)?;
    emit_v4(info, meta, cfg, hs, gw, ng, &units, None, pulse)
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn emit_v4(
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &QuickConfig,
    hs: usize,
    gw: usize,
    ng: usize,
    units: &[Vec<u8>],
    checksum: Option<crate::HashAlgorithm>,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let mut head = Vec::new();
    crate::put_varint(
        &mut head,
        crate::v1::H_QUICK
            | if cfg.bit_smarts != QuickBitSmarts::Off {
                crate::v1::H_QUICK_BITS
            } else {
                0
            },
    );
    head.push(1);
    crate::put_varint(&mut head, hs as u64);
    crate::put_varint(&mut head, if ng == 1 { 0 } else { gw as u64 });
    crate::v4::emit::encode_numeric_v4_file(
        info,
        meta,
        &head,
        units,
        features(cfg.bit_smarts),
        &[],
        checksum,
        pulse,
    )
}

#[cfg(feature = "encode")]
fn encode_units(
    pixels: &[u8],
    stride: usize,
    info: &ImageInfo,
    cfg: &QuickConfig,
    pulse: &dyn Pulse,
) -> Result<(usize, usize, usize, Vec<Vec<u8>>), Error> {
    pulse.check().map_err(|_| Error::Cancelled)?;
    info.validate_precision()?;
    info.checked_buffer_len().ok_or(Error::TooLarge)?;
    shape(info, info.width as usize, info.height as usize)
        .check(pixels.len(), stride)
        .map_err(Error::InvalidInput)?;
    if cfg.stripe_rows == 0 {
        return Err(Error::InvalidInput("quick stripe rows"));
    }
    let hs = (cfg.stripe_rows as usize).min(info.height as usize);
    let gw = if cfg.column_groups == 0 {
        info.width
    } else {
        cfg.column_groups.min(info.width)
    } as usize;
    let ng = (info.width as usize).div_ceil(gw);
    let count = (info.height as usize)
        .div_ceil(hs)
        .checked_mul(ng)
        .ok_or(Error::TooLarge)?;
    let mut items = Vec::new();
    items
        .try_reserve_exact(count)
        .map_err(|_| Error::TooLarge)?;
    items.extend(0..count);
    let progress = pulse.live();
    let units = crate::par::par_map(items, cfg.threads, |_, u| {
        let y = (u / ng) * hs;
        let x = (u % ng) * gw;
        let s = shape(
            info,
            gw.min(info.width as usize - x),
            hs.min(info.height as usize - y),
        );
        let unit = unit_encode(
            &pixels[y * stride + x * info.bytes_per_pixel()..],
            stride,
            s,
            cfg.bit_smarts,
            pulse,
        )?;
        progress.step(1).map_err(|_| Error::Cancelled)?;
        Ok(unit)
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    Ok((hs, gw, ng, units))
}

#[cfg(feature = "encode")]
pub(crate) fn unit_encode(
    input: &[u8],
    stride: usize,
    shape: pixels::Shape,
    bit_smarts: QuickBitSmarts,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let row = shape
        .check(input.len(), stride)
        .map_err(Error::InvalidInput)?;
    let raw = row.checked_mul(shape.height).ok_or(Error::TooLarge)?;
    let bound = raw
        .checked_add(
            shape
                .width
                .checked_mul(shape.height)
                .ok_or(Error::TooLarge)?,
        )
        .and_then(|n| n.checked_add(1))
        .ok_or(Error::TooLarge)?;
    #[cfg(target_endian = "big")]
    let (native, stride) = {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(raw).map_err(|_| Error::TooLarge)?;
        for y in 0..shape.height {
            for sample in input[y * stride..][..row].chunks_exact(shape.bytes) {
                bytes.extend(sample.iter().rev());
            }
        }
        (bytes, row)
    };
    #[cfg(target_endian = "big")]
    let input = native.as_slice();
    let mut out = Vec::new();
    out.try_reserve_exact(bound).map_err(|_| Error::TooLarge)?;
    out.push(1);
    let mut cancelled = false;
    let result = pixels::encode_into(input, stride, shape, &mut out, &mut || {
        if pulse.check().is_err() {
            cancelled = true;
            Err("cancelled")
        } else {
            Ok(())
        }
    });
    if cancelled {
        return Err(Error::Cancelled);
    }
    result.map_err(Error::InvalidInput)?;
    if out.len() > raw {
        // includes the packet subtype; raw wins ties
        out.clear();
        out.push(0);
        for y in 0..shape.height {
            pulse.check().map_err(|_| Error::Cancelled)?;
            out.extend_from_slice(&input[y * stride..][..row]);
        }
    }
    if bit_smarts != QuickBitSmarts::Off {
        let mut cancelled = false;
        let mut check = || {
            if pulse.check().is_err() {
                cancelled = true;
                Err("cancelled")
            } else {
                Ok(())
            }
        };
        let packed = if bit_smarts == QuickBitSmarts::Packets {
            planes::encode(input, stride, shape, &mut check)
        } else {
            planes::encode_variant(input, stride, shape, false, &mut check)
        };
        if cancelled {
            return Err(Error::Cancelled);
        }
        let packed = packed.map_err(plane_error)?;
        if packed.len() < out.len() {
            out = packed;
        }
    }
    Ok(out)
}

#[cfg(feature = "encode")]
pub(crate) fn features(bits: QuickBitSmarts) -> crate::parse::header::Features {
    let f = crate::parse::header::Features::EMPTY.with(crate::Feature::QuickPixels);
    if bits == QuickBitSmarts::Off {
        f
    } else {
        f.with(crate::Feature::QuickBitSmarts)
    }
}
fn plane_error(error: &'static str) -> Error {
    match error {
        "allocation" | "plane size" => Error::TooLarge,
        "unsupported quick plane mode" => Error::Unsupported(error),
        _ => Error::Corrupt(error),
    }
}
pub(crate) fn state_bytes(info: &ImageInfo, width: u128, bits: bool) -> Result<u128, Error> {
    let base = core::mem::size_of::<State>() as u128;
    if !bits {
        return Ok(base);
    }
    planes::working_bytes(width, info.bytes_per_pixel() as u128)
        .and_then(|heap| base.checked_add(heap))
        .ok_or(Error::TooLarge)
}

pub(crate) struct State {
    packet: Option<pixels::Decoder>,
    planes: Option<planes::State>,
    shape: pixels::Shape,
    row: usize,
}
impl State {
    pub(crate) fn new_rectangle(
        p: &crate::v1::Parsed<'_>,
        width: usize,
        rows: usize,
        bytes: &[u8],
    ) -> Result<Self, Error> {
        if width == 0
            || width > p.info.width as usize
            || rows == 0
            || rows > p.hs
            || rows > p.info.height as usize
        {
            return Err(Error::Corrupt("quick rectangle geometry"));
        }
        let shape = shape(&p.info, width, rows);
        let row = shape.row().map_err(Error::Corrupt)?;
        #[cfg(all(feature = "lab", feature = "std"))]
        crate::trace::quick_unit(
            bytes,
            p.info.channels,
            shape.bytes,
            shape.width.saturating_mul(shape.height),
        );
        let mut bit_planes = None;
        let packet = match bytes.first() {
            Some(0) => {
                if bytes.len()
                    != row
                        .checked_mul(shape.height)
                        .and_then(|n| n.checked_add(1))
                        .ok_or(Error::TooLarge)?
                {
                    return Err(Error::Corrupt("quick raw unit length"));
                }
                None
            }
            Some(1) => Some(pixels::Decoder::new(shape).map_err(Error::Corrupt)?),
            Some(2) => {
                if !p.quick_bits {
                    return Err(Error::Corrupt("quick bit planes without declaration"));
                }
                bit_planes = Some(planes::State::new(shape, bytes).map_err(plane_error)?);
                None
            }
            Some(_) => return Err(Error::Unsupported("quick unit mode")),
            None => return Err(Error::Corrupt("truncated quick unit")),
        };
        Ok(Self {
            packet,
            planes: bit_planes,
            shape,
            row: 0,
        })
    }
    pub(crate) fn done(&self) -> bool {
        self.row == self.shape.height
    }
    pub(crate) fn next(&mut self, bytes: &[u8], out: &mut [u8]) -> Result<(), Error> {
        let n = self.shape.row().map_err(Error::Corrupt)?;
        if out.len() < n {
            return Err(Error::InvalidInput("short output row"));
        }
        if self.done() {
            return Err(Error::Corrupt("quick unit exhausted"));
        }
        if let Some(planes) = &mut self.planes {
            planes.next(bytes, &mut out[..n]).map_err(plane_error)?;
        } else if let Some(packet) = &mut self.packet {
            packet
                .next(&bytes[1..], &mut out[..n])
                .map_err(Error::Corrupt)?;
        } else {
            let start = 1 + self.row * n;
            out[..n].copy_from_slice(&bytes[start..start + n]);
        }
        #[cfg(target_endian = "big")]
        for sample in out[..n].chunks_exact_mut(self.shape.bytes) {
            sample.reverse();
        }
        self.row += 1;
        Ok(())
    }
}

// Conservative owned-capacity admission, not an RSS prediction. Includes packet
// worst case, retained units, assembly/finalizer copies and scheduler descriptors.
#[cfg(feature = "encode")]
pub(crate) fn working_bytes(
    info: &ImageInfo,
    cfg: &QuickConfig,
    metadata: u128,
) -> Result<u128, Error> {
    if cfg.stripe_rows == 0 || info.width == 0 || info.height == 0 {
        return Err(Error::InvalidInput("quick geometry"));
    }
    let w = u128::from(info.width);
    let h = u128::from(info.height);
    let gw = if cfg.column_groups == 0 {
        w
    } else {
        u128::from(cfg.column_groups).min(w)
    };
    let units = w.div_ceil(gw) * h.div_ceil(u128::from(cfg.stripe_rows));
    let bytes = w * h * (info.bytes_per_pixel() as u128 + 1);
    metadata
        .checked_mul(8)
        .and_then(|n| {
            n.checked_add(
                (if cfg.bit_smarts == QuickBitSmarts::Off {
                    8
                } else {
                    12
                }) * bytes
                    + (if cfg.bit_smarts == QuickBitSmarts::Off {
                        512
                    } else {
                        4096
                    }) * units
                    + (1 << 20),
            )
        })
        .ok_or(Error::TooLarge)
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::{Channels, SampleType, StreamDecoder};
    fn file(body: &[u8], declared: bool) -> Vec<u8> {
        let info = ImageInfo::new(3, 2, Channels::Rgb, SampleType::U8);
        let features = if declared {
            crate::Features::EMPTY.with(crate::Feature::QuickPixels)
        } else {
            crate::Features::EMPTY
        };
        crate::v4::emit::encode_numeric_v4_file(
            &info,
            &Metadata::default(),
            &[8, 1, 2, 0],
            &[body.to_vec()],
            features,
            &[],
            None,
            &how_far::NoPulse,
        )
        .unwrap()
    }
    #[test]
    fn bounded_packets_reject_missing_excess_and_unknown_syntax() {
        // Six initially black RGB pixels, crossing the row boundary.
        let valid = file(&[1, 0xc5], true);
        assert_eq!(crate::v1::decode(&valid).unwrap().1, alloc::vec![0;18]);
        assert_eq!(
            crate::v1::decode(&file(&[1, 0xc5], false)).err(),
            Some(Error::Corrupt(
                "quick pixels without the feature quick_pixels"
            ))
        );
        for body in [
            &[][..],
            &[0],
            &[0; 18],
            &[0; 20],
            &[1],
            &[1, 0xfe, 1, 2],
            &[1, 0xc6],
            &[1, 0xc5, 0],
        ] {
            let bad = file(body, true);
            assert!(crate::v1::decode(&bad).is_err(), "{body:?}");
            match StreamDecoder::new(&bad) {
                Err(_) => {}
                Ok(mut stream) => {
                    let mut row = [0xa5; 9];
                    let mut failure = None;
                    for _ in 0..3 {
                        if let Err(e) = stream.next_row(&mut row) {
                            failure = Some(e);
                            break;
                        }
                    }
                    let failure = failure.expect("malformed unit must fail");
                    assert_eq!(stream.next_row(&mut row), Err(failure));
                }
            }
        }
        assert_eq!(
            crate::v1::decode(&file(&[2], true)).err(),
            Some(Error::Corrupt("quick bit planes without declaration"))
        );
        assert_eq!(
            crate::v1::decode(&file(&[3], true)).err(),
            Some(Error::Unsupported("quick unit mode"))
        );
    }
    #[test]
    fn bit_plane_declarations_and_bounded_envelopes() {
        fn smart(body: &[u8], flags: u8, features: crate::Features) -> Vec<u8> {
            let info = ImageInfo::new(3, 2, Channels::Rgb, SampleType::U8);
            crate::v4::emit::encode_numeric_v4_file(
                &info,
                &Metadata::default(),
                &[flags, 1, 2, 0],
                &[body.to_vec()],
                features,
                &[],
                None,
                &how_far::NoPulse,
            )
            .unwrap()
        }
        let features = crate::Features::EMPTY
            .with(crate::Feature::QuickPixels)
            .with(crate::Feature::QuickBitSmarts);
        let valid = [2, 2, 2, 2, 2, 10, 7, 0, 7, 1];
        let file = smart(&valid, 24, features);
        assert_eq!(crate::v1::decode(&file).unwrap().1, alloc::vec![10;18]);
        for (flags, f) in [
            (16, features),
            (24, crate::Features::EMPTY.with(crate::Feature::QuickPixels)),
            (8, features),
        ] {
            assert!(matches!(
                crate::v1::decode(&smart(&valid, flags, f)),
                Err(Error::Corrupt(_))
            ));
        }
        assert_eq!(
            crate::v1::decode(&smart(&[2, 1, 2, 2, 8, 2, 10, 2, 10], 24, features)).err(),
            Some(Error::Unsupported("unsupported quick plane mode"))
        );
        for body in [
            &[2, 0x82, 0, 2, 2, 2, 10, 2, 10, 2, 10][..],
            &[2, 2, 2, 2, 7, 0, 2, 10, 2, 10],
            &[2, 2, 2, 2, 2, 10, 2, 10, 2, 10, 0],
        ] {
            assert!(matches!(
                crate::v1::decode(&smart(body, 24, features)),
                Err(Error::Corrupt(_))
            ));
        }
    }
    #[test]
    fn fallback_bound_and_packet_run_choice() {
        let shape = pixels::Shape {
            width: 64,
            height: 3,
            channels: 3,
            bytes: 1,
        };
        let zero = alloc::vec![0;64*3*3];
        assert_eq!(
            unit_encode(&zero, 192, shape, QuickBitSmarts::Off, &how_far::NoPulse).unwrap()[0],
            1
        );
        let mut state = 0x19572132u32;
        let noisy: Vec<_> = (0..zero.len())
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        let bytes =
            unit_encode(&noisy, 192, shape, QuickBitSmarts::Off, &how_far::NoPulse).unwrap();
        assert_eq!(bytes[0], 0);
        assert_eq!(bytes.len(), noisy.len() + 1);
        assert_eq!(&bytes[1..], noisy);
    }
}
