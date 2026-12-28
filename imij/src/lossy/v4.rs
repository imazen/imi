//! V4 coefficient models use the existing checked tables and entropy kernels.

use alloc::vec::Vec;

use super::{
    Geom, Group, LossyEntropy, NCH, RansTables, Tables, decode_coefficient_unit, huf, ternary,
};
use crate::Error;
use crate::bits::BitReader;
use crate::decode_resources::DecodeSession;
use crate::parse::limits::Admission;

const MAX_TABLE_BYTES: usize = 64 * 1024;

#[allow(clippy::large_enum_variant)]
pub(in crate::lossy) enum DecodedAc {
    RunLevel(Tables, RansTables),
    SplitHuf(huf::HufTables, huf::Dec, huf::WidRows),
    TernaryHuf(
        ternary::TernaryTables,
        ternary::TernaryDec,
        ternary::TernaryRows,
    ),
}

impl DecodedAc {
    fn read(
        bytes: &[u8],
        mode: LossyEntropy,
        bank: Option<&'static crate::seeds::Bank>,
    ) -> Result<Self, Error> {
        if bytes.is_empty() || bytes.len() > MAX_TABLE_BYTES {
            return Err(Error::TooLarge);
        }
        let mut bits = BitReader::new(bytes);
        let model = match mode {
            LossyEntropy::RunLevel => {
                let tables = Tables::read(&mut bits, mode, bank)?;
                let rans = RansTables::new(&tables);
                Self::RunLevel(tables, rans)
            }
            LossyEntropy::SplitHuf => {
                let ht = huf::HufTables::read(&mut bits, bank)?;
                let dec = ht.dec();
                let rows = huf::WidRows::new(&ht);
                Self::SplitHuf(ht, dec, rows)
            }
            LossyEntropy::TernaryHuf => {
                let tt = ternary::TernaryTables::read(&mut bits, bank)?;
                let dec = tt.dec();
                let rows = ternary::TernaryRows::new(&tt);
                Self::TernaryHuf(tt, dec, rows)
            }
        };
        let used = bits.bits_read() as usize;
        if used.div_ceil(8) != bytes.len()
            || (!used.is_multiple_of(8) && bytes[used / 8] >> (used % 8) != 0)
        {
            return Err(Error::Corrupt("catalog model padding or trailing bytes"));
        }
        Ok(model)
    }
}

#[cfg(feature = "encode")]
pub(crate) mod convert;
#[cfg(all(feature = "encode", feature = "std"))]
pub(crate) mod encode;
pub(super) mod setup;
pub use setup::LossySetup;
mod models;
pub use models::LossyModels;
pub(crate) use models::{Definition, Model, ModelResolver};
pub(crate) use work::read_unit;
mod work;
pub(crate) use work::{LossyAcScratch, StoredLossyUnit};
pub use work::{LossyGroupInputs, LossyUnit};
mod stream;
pub use stream::{ExactPlan, LossyEvent, LossyGroupDecoder};
mod assemble;
pub use assemble::LossyWork;
#[cfg(feature = "std")]
pub(crate) use assemble::{Assembler, AssemblerState};
pub(crate) use assemble::{NumericDependency, plane_capacity, prepare_group};
#[cfg(feature = "std")]
pub(crate) use stream::LossyState;
#[cfg(feature = "lab")]
mod inspect;
#[cfg(all(feature = "lab", feature = "encode"))]
pub(crate) use inspect::{
    chroma_lab_byte_parts as inspect_chroma_lab_byte_parts,
    chroma_lab_parameters as inspect_chroma_lab_parameters,
    chroma_lab_unpack as inspect_chroma_lab_unpack, quantized as inspect_quantized,
    small_stats as inspect_small_stats, superblock_stats as inspect_superblock_stats,
};
#[cfg(feature = "lab")]
pub(crate) use inspect::{dc_image as inspect_dc_image, models as inspect_models};
mod file;
pub use file::LossyFile;

#[cfg(all(test, feature = "encode"))]
mod combinatorial_tests;
#[cfg(all(test, feature = "lab", feature = "encode"))]
mod tests;

/// An immutable V4 AC definition, independent of unit geometry and settings.
/// This is a coefficient component, not a lossy file/pixel decoder. The owning
/// driver admits its framed input, declared bank and definition lifetime.
pub struct AcModel {
    model: DecodedAc,
    coder: LossyEntropy,
    _charge: crate::decode_resources::V4Retained,
}

impl AcModel {
    /// Parse a complete table blob. The V4 setup must have declared a nonzero
    /// bank before this operation; unknown banks and retired coders refuse.
    /// Framed definition input is charged by the outer object driver.
    pub fn read<C: Fn() -> bool + Sync>(
        coder: LossyEntropy,
        bank_id: u64,
        definition: &[u8],
        session: &DecodeSession<C>,
    ) -> Result<Self, Error> {
        let scope = session.v4_model_scope();
        let bank = if bank_id == 0 {
            None
        } else {
            Some(crate::seeds::bank(bank_id).ok_or(Error::Unsupported("V4 AC model bank"))?)
        };
        session.adapter_work(definition.len() as u128 + 1)?;
        session.v4_models().ac_models(1)?;
        session
            .v4_models()
            .hint(core::mem::size_of::<Self>() + 2 * core::mem::size_of::<usize>())?;
        let model = DecodedAc::read(definition, coder, bank)?;
        Ok(Self {
            model,
            coder,
            _charge: scope.commit()?,
        })
    }

    pub const fn coder(&self) -> LossyEntropy {
        self.coder
    }

    /// Decode only AC spectra; DC slots are zero until the owning driver fills
    /// their coverage. Output is parent-row-major, then parent/three planes/64
    /// raster coefficients. `row_stride` counts i32 coefficients, not bytes.
    /// The driver separately validates settings and unused sampled coefficients.
    /// Scratch is bounded per group and released after this call. Caller output
    /// and framed entropy input retain their own admission/queue ownership.
    pub fn decode_into<C: Fn() -> bool + Sync>(
        &self,
        width: u32,
        height: u32,
        entropy: &[u8],
        output: &mut [i32],
        row_stride: usize,
        session: &DecodeSession<C>,
    ) -> Result<(), Error> {
        if width == 0 || height == 0 {
            return Err(Error::Corrupt("V4 AC group geometry"));
        }
        let cols = (width as usize).div_ceil(8);
        let rows = (height as usize).div_ceil(8);
        let row = cols.checked_mul(NCH * 64).ok_or(Error::TooLarge)?;
        let required = (rows - 1)
            .checked_mul(row_stride)
            .and_then(|n| n.checked_add(row))
            .ok_or(Error::TooLarge)?;
        if row_stride < row || output.len() < required {
            return Err(Error::InvalidInput("V4 coefficient stride/extent"));
        }
        let count = rows.checked_mul(row).ok_or(Error::TooLarge)?;
        let blocks = rows.checked_mul(cols).ok_or(Error::TooLarge)?;
        let qlen = count.checked_add(64).ok_or(Error::TooLarge)?;
        let elen = blocks
            .checked_mul(NCH)
            .and_then(|n| n.checked_add(1))
            .ok_or(Error::TooLarge)?;
        // The common plan includes all Huffman side vectors (luma/chroma,
        // table IDs and flattened widths), not only the caller's width array.
        let scratch = crate::decoder_memory::lossy_stripe_bytes(u128::from(width), rows as u128)?
            .checked_add(16 * 1024)
            .ok_or(Error::TooLarge)?;
        let _working = session.v4_working(scratch)?;
        session.adapter_work(count as u128 + entropy.len() as u128 + 1)?;
        let mut q = Vec::new();
        q.try_reserve_exact(qlen).map_err(|_| Error::TooLarge)?;
        let mut eobs = Vec::new();
        eobs.try_reserve_exact(elen).map_err(|_| Error::TooLarge)?;
        let g = Geom::new(
            width,
            height,
            u32::try_from(rows).map_err(|_| Error::TooLarge)?,
        );
        let mut wid = Vec::new();
        let mut huf = super::huf::Scratch::default();
        let mut ternary_sc = super::ternary::Scratch::default();
        self.decode_quantized(
            &g,
            entropy,
            &mut q,
            &mut eobs,
            &mut wid,
            &mut huf,
            &mut ternary_sc,
        )?;
        for y in 0..rows {
            session.adapter_work(1)?;
            output[y * row_stride..y * row_stride + row]
                .copy_from_slice(&q[y * row..(y + 1) * row]);
        }
        Ok(())
    }

    // The owner admits/reserves the coefficient and side buffers before this
    // shared call. Preserve original EOB/group counts for merged reconstruction.
    #[allow(clippy::too_many_arguments)]
    fn decode_quantized(
        &self,
        g: &Geom,
        entropy: &[u8],
        q: &mut Vec<i32>,
        eobs: &mut Vec<u8>,
        wid: &mut Vec<u8>,
        huf: &mut super::huf::Scratch,
        ternary_sc: &mut super::ternary::Scratch,
    ) -> Result<(), Error> {
        let (consumed, available) = decode_coefficient_unit(
            g,
            0,
            &self.model,
            entropy,
            Group::ALL,
            true,
            q,
            eobs,
            wid,
            huf,
            ternary_sc,
        )?;
        if consumed > available {
            return Err(Error::Corrupt("V4 coefficient lane overrun"));
        }
        Ok(())
    }

    /// Decodes only the Split-Huffman side streams (`eobs` and `wid`), returning
    /// the raw `(mag, sgn)` bitstreams so callers can fuse coefficient unpacking
    /// with L1-resident IDCT reconstruction without touching a stripe-wide `q`.
    fn decode_split_side<'a>(
        &self,
        g: &Geom,
        entropy: &'a [u8],
        eobs: &mut Vec<u8>,
        wid: &mut Vec<u8>,
        huf: &mut super::huf::Scratch,
    ) -> Result<Option<(&'a [u8], &'a [u8])>, Error> {
        let DecodedAc::SplitHuf(ht, d, rows) = &self.model else {
            return Ok(None);
        };
        super::decode_split_side(g, 0, entropy, (ht, d, rows), eobs, wid, huf).map(Some)
    }

    /// Decodes only the Ternary-Huffman side streams (`eobs`, `tris`, and `w2`),
    /// returning the raw `(mag, sgn)` bitstreams for fused reconstruction.
    fn decode_ternary_side<'a>(
        &self,
        g: &Geom,
        entropy: &'a [u8],
        eobs: &mut Vec<u8>,
        w2: &mut Vec<u8>,
        ternary_sc: &mut super::ternary::Scratch,
    ) -> Result<Option<(&'a [u8], &'a [u8])>, Error> {
        let DecodedAc::TernaryHuf(tt, d, rows) = &self.model else {
            return Ok(None);
        };
        super::decode_ternary_side(g, 0, entropy, (tt, d, rows), eobs, w2, ternary_sc).map(Some)
    }
}

#[cfg(all(test, feature = "lab", feature = "encode"))]
mod ac_tests {
    use super::*;
    use crate::decode_resources::DecodePolicy;
    use crate::{Channels, ImageInfo, ImiEncoderConfig, LossyColor, Metadata, SampleType};
    use alloc::vec;

    fn source(
        width: u32,
        coder: LossyEntropy,
        bank: u64,
        compact: bool,
    ) -> (ImageInfo, Vec<i32>, Vec<u8>) {
        let info = ImageInfo::new(width, 29, Channels::Rgb, SampleType::U8);
        let blocks = (info.width as usize).div_ceil(8) * (info.height as usize).div_ceil(8);
        let mut q = vec![0; blocks * NCH * 64];
        for b in 0..blocks {
            for c in 0..NCH {
                for k in 0..64 {
                    q[(b * NCH + c) * 64 + k] = if k == 0 {
                        ((b * 13 + c * 7) % 41) as i32 - 20
                    } else if k == 63 && b.is_multiple_of(7) {
                        (1 << 20) - 1
                    } else if (b * 31 + c * 7 + k).is_multiple_of(11) {
                        ((k * 19 + b * c) % 27) as i32 - 13
                    } else {
                        0
                    };
                }
            }
        }
        let cfg = ImiEncoderConfig::lossy(50.0)
            .with_column_groups(match width {
                41 => Some(16),
                137 => Some(128),
                _ => None,
            })
            .tune_lossy(|t| {
                t.color = LossyColor::QYbr;
                t.entropy = coder;
                t.stripe_block_rows = 2;
                t.compact_streams = compact;
                t.exact_blocks = Some(0.0);
                t.small_transforms = false;
                t.adaptive_partitions = false;
                t.lab.seed_bank = bank;
                t.lab.seed_exact = bank != 0;
            });
        // Encode quantized spectra directly to a V4 file and exercise independent
        // V4 AcModel definitions and per-unit decoding over its records.
        let file =
            crate::lab::encode_lossy_quantized(&info, &Metadata::default(), &cfg, &q).unwrap();
        (info, q, file)
    }

    fn v4_ac_definition(file: &[u8]) -> (u64, Vec<u8>) {
        let session = DecodeSession::new(DecodePolicy::default());
        let parsed = LossyFile::open(
            file,
            crate::v4::TileLimits {
                max_object_bytes: u64::MAX,
                max_tile_bytes: u64::MAX,
            },
            &session,
        )
        .unwrap();
        let digest = parsed.inspection_setup().encoded_trailer_len();
        let mut r = crate::ByteReader::new(parsed.inspection_objects());
        while r.remaining() != 0 {
            let kind = r.varint().unwrap();
            let length = r.var_usize().unwrap();
            let body = r.bytes(length).unwrap();
            let payload = &body[..length - digest];
            if kind == crate::registry::MODEL_DEFINITION {
                let def = Definition::read(parsed.inspection_setup(), payload).unwrap();
                if def.role == 1 {
                    return (def.inspection_bank(), def.inspection_bytes().to_vec());
                }
            }
        }
        panic!("V4 lossy file missing AC model definition");
    }

    #[test]
    fn v4_ac_definitions_decode_supplied_spectra_with_both_coders_banks_and_restarts() {
        for width in [41, 137, 265] {
            for coder in [
                LossyEntropy::RunLevel,
                LossyEntropy::SplitHuf,
                LossyEntropy::TernaryHuf,
            ] {
                for bank in [0, 1] {
                    for compact in [false, true] {
                        let (info, expected, file) = source(width, coder, bank, compact);
                        let (actual_bank, definition) = v4_ac_definition(&file);
                        let session = DecodeSession::new(DecodePolicy::default());
                        let model =
                            AcModel::read(coder, actual_bank, &definition, &session).unwrap();
                        assert_eq!(model.coder(), coder);
                        let image_bw = (info.width as usize).div_ceil(8);
                        let parsed = LossyFile::open(
                            &file,
                            crate::v4::TileLimits {
                                max_object_bytes: u64::MAX,
                                max_tile_bytes: u64::MAX,
                            },
                            &session,
                        )
                        .unwrap();
                        parsed
                            .visit_units(|event| {
                                if let LossyEvent::Unit { work, .. } = event
                                    && work.role() == 1
                                {
                                    let rect = work.setup().group_rect(work.id())?;
                                    let bw = rect.width().div_ceil(8) as usize;
                                    let bh = rect.height().div_ceil(8) as usize;
                                    let a = rect.y() as usize / 8;
                                    let x_blk = rect.x() as usize / 8;
                                    let row = bw * NCH * 64;
                                    let stride = row + 17;
                                    let mut output = vec![i32::MIN; stride * bh];
                                    let worker = DecodeSession::new(DecodePolicy::default());
                                    model.decode_into(
                                        rect.width(),
                                        rect.height(),
                                        work.inspection_ac_slice()?,
                                        &mut output,
                                        stride,
                                        &worker,
                                    )?;
                                    for r in 0..bh {
                                        for bx in 0..bw {
                                            for c in 0..NCH {
                                                for k in 0..64 {
                                                    let src = ((((a + r) * image_bw + x_blk + bx)
                                                        * NCH
                                                        + c)
                                                        * 64)
                                                        + k;
                                                    let dst =
                                                        r * stride + (bx * NCH + c) * 64 + k;
                                                    assert_eq!(
                                                        output[dst],
                                                        if k == 0 { 0 } else { expected[src] },
                                                        "{coder:?} bank={actual_bank} compact={compact} id={} ({r},{bx},{c},{k})",
                                                        work.id(),
                                                    );
                                                }
                                            }
                                        }
                                        assert!(
                                            output[r * stride + row..(r + 1) * stride]
                                                .iter()
                                                .all(|&v| v == i32::MIN)
                                        );
                                    }
                                }
                                Ok(())
                            })
                            .unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn v4_ac_limits_bad_definitions_and_strides_refuse_without_touching_output() {
        let (_, _, file) = source(41, LossyEntropy::RunLevel, 0, false);
        let (_, definition) = v4_ac_definition(&file);
        let session = DecodeSession::new(DecodePolicy::default());
        assert!(AcModel::read(LossyEntropy::RunLevel, u64::MAX, &definition, &session).is_err());
        for count in [0, 1, definition.len() / 2] {
            let session = DecodeSession::new(DecodePolicy::default());
            assert!(
                AcModel::read(LossyEntropy::RunLevel, 0, &definition[..count], &session).is_err()
            );
        }
        let session = DecodeSession::new(DecodePolicy::default().with_max_working_bytes(0));
        assert!(AcModel::read(LossyEntropy::RunLevel, 0, &definition, &session).is_err());
        let session = DecodeSession::new(DecodePolicy::default());
        let model = AcModel::read(LossyEntropy::RunLevel, 0, &definition, &session).unwrap();
        let mut output = [i32::MIN; NCH * 64];
        assert!(
            model
                .decode_into(8, 8, &[], &mut output, NCH * 64 - 1, &session)
                .is_err()
        );
        assert!(output.iter().all(|&v| v == i32::MIN));
        let session = DecodeSession::with_cancel(DecodePolicy::default(), || true);
        assert!(
            model
                .decode_into(8, 8, &[], &mut output, NCH * 64, &session)
                .is_err()
        );
    }
}
