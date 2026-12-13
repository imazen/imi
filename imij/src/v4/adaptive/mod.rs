//! Unified V4 Adaptive rANS Model Table (`H_ADAPTIVE_MODELS`, feature 33).
//!
//! Provides the structured, self-describing model header grammar and
//! enumerated profile admission defined in `fold-design.md` Rev 2:
//! - Syntax / reserved-bit / cap violations fail closed with `Error::Corrupt`
//!   before allocating decode LUTs.
//! - Syntactically valid parameter tuples outside the admitted profile table
//!   fail closed with `Error::Unsupported("V4 adaptive model profile")` before
//!   allocating decode LUTs.
//! - Active normative setup caps: `adaptive_table_len <= 256 KiB`, expanded
//!   setup LUT sum across all models and slots `<= 2 MiB`, inline per-group
//!   table `<= 16 KiB`.
//! - Mandatory strict terminal-state validation (`wp == word_count`,
//!   `run == 0`, active and inactive `x == 65536`, no trailing bytes) on every
//!   admitted profile.

use alloc::vec::Vec;

use crate::coding_layout::{Layout, MAX_SLOTS};
use crate::parse::limits::Admission;
#[cfg(feature = "encode")]
use crate::put_varint;
use crate::rans::{CLASSES, NL};
use crate::tokens::TokenCfg;
use crate::v1::{NumericCore, OutMap};
use crate::{ByteReader, Channels, Error, ImageInfo, SampleType};

pub(crate) mod cres;
pub(crate) mod freq;
pub(crate) mod nctx;
pub(crate) mod nsum;

#[cfg(all(test, feature = "encode"))]
mod conformance_tests;
#[cfg(all(test, feature = "encode"))]
mod tests;

/// Maximum wire size of `adaptive_table` in V4 setup (256 KiB).
pub(crate) const MAX_ADAPTIVE_TABLE_BYTES: usize = 262_144;
/// Active normative cap on total expanded setup LUT bytes across all declared
/// `SetupImmutable` models and slots (2 MiB).
pub(crate) const MAX_EXPANDED_LUT_BYTES: u128 = 2_097_152;
/// Maximum wire size of inline frequency tables per group (16 KiB).
#[allow(dead_code)]
pub(crate) const MAX_INLINE_TABLE_BYTES: usize = 16_384;
/// Maximum number of models in one `AdaptiveModelTable`.
pub(crate) const MAX_MODEL_COUNT: usize = 16;

/// `table_flags` bit 0: independent `model_id` per coded slot.
pub(crate) const TABLE_FLAG_PER_SLOT_SELECT: u8 = 1 << 0;
/// `table_flags` bit 1: per-slot constant-value shortcut (`slot_mode`).
pub(crate) const TABLE_FLAG_ALLOW_CONST_SLOT: u8 = 1 << 1;
const TABLE_FLAGS_KNOWN: u8 = TABLE_FLAG_PER_SLOT_SELECT | TABLE_FLAG_ALLOW_CONST_SLOT;

pub(crate) const BAD_ADAPTIVE: Error = Error::Corrupt("V4 adaptive model table");

/// Context neighborhood model (`header_0` bits `0..=2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum CtxModel {
    NeighbourSum = 0,
    ClusteredRes = 1,
    NorthOnly = 2,
}

impl CtxModel {
    fn from_code(code: u8) -> Result<Self, Error> {
        match code {
            0 => Ok(Self::NeighbourSum),
            1 => Ok(Self::ClusteredRes),
            2 => Ok(Self::NorthOnly),
            _ => Err(Error::Corrupt("V4 adaptive reserved ctx_model")),
        }
    }
}

/// Canonical unified predictor set (`header_0` bits `5..=6`).
///
/// Every profile uses ONE shared canonical predictor ID numbering (`0..=9`):
/// `0 = W`, `1 = N`, `2 = AvgWN`, `3 = MED`, `4 = Grad`, `5 = Paeth`,
/// `6 = AvgWNe`, `7 = ClampedGradMod`, `8 = AvgNNeMod`, `9 = Planar3Mod`.
/// (`Base7` reuses `7..=9` for inter-frame `Ref`, `RefW`, `RefN` exclusively
/// when `inter == true` on `P_NSUM_STD`.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum PredSet {
    Base7 = 0,
    Mod10 = 1,
    Nctx5 = 2,
}

impl PredSet {
    fn from_code(code: u8) -> Result<Self, Error> {
        match code {
            0 => Ok(Self::Base7),
            1 => Ok(Self::Mod10),
            2 => Ok(Self::Nctx5),
            _ => Err(Error::Corrupt("V4 adaptive reserved pred_set")),
        }
    }

    /// Whether canonical predictor ID `pred` is valid in this predictor set.
    #[inline]
    pub(crate) const fn admits(self, pred: u8, inter: bool) -> bool {
        match self {
            Self::Base7 => pred <= 6 || (inter && pred <= 9),
            Self::Mod10 => pred <= 9,
            Self::Nctx5 => matches!(pred, 0 | 1 | 2 | 3 | 7),
        }
    }
}

/// Frequency-table lifetime (`header_0` bit 7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum TableScope {
    SetupImmutable = 0,
    InlinePerGroup = 1,
}

/// Syntactically validated `AdaptiveModelDef` header (before `slot_tables`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ModelHeader {
    pub(crate) ctx_model: CtxModel,
    pub(crate) log_m: u8,
    pub(crate) pred_set: PredSet,
    pub(crate) table_scope: TableScope,
    pub(crate) nctx: u8,
    pub(crate) allow_runs: bool,
    pub(crate) cross_channel: bool,
    pub(crate) direct_u8: bool,
    /// `0` = shared per-row predictors once per group (Tag 0 style);
    /// `1` = independent per-slot per-row predictors (Tag 1 / Tag 4 style).
    pub(crate) per_slot_predictors: bool,
    pub(crate) k: u8,
    pub(crate) m: u8,
    pub(crate) rk: u8,
    pub(crate) rm: u8,
    pub(crate) ctx_shift: u8,
    #[allow(dead_code)]
    pub(crate) thresh_mode: u8,
    #[allow(dead_code)]
    pub(crate) thresholds: Option<[u32; 3]>,
}

impl ModelHeader {
    /// Parse and syntactically validate one `AdaptiveModelDef` header.
    /// Any reserved bit or out-of-range field fails with `Error::Corrupt`.
    fn parse(r: &mut ByteReader<'_>, layout: &Layout, lanes: usize) -> Result<Self, Error> {
        let max_depth = layout.slot_bits.iter().copied().max().unwrap_or(0);
        if max_depth == 0 || layout.slot_bits.is_empty() || layout.slot_bits.len() > MAX_SLOTS {
            return Err(BAD_ADAPTIVE);
        }
        let h0 = r.u8()?;
        let h1 = r.u8()?;

        let ctx_model = CtxModel::from_code(h0 & 0x07)?;
        let log_m = match (h0 >> 3) & 0x03 {
            0 => 8u8,
            1 => 9u8,
            2 => 10u8,
            _ => return Err(Error::Corrupt("V4 adaptive reserved scale_code")),
        };
        let pred_set = PredSet::from_code((h0 >> 5) & 0x03)?;
        let table_scope = if (h0 & 0x80) == 0 {
            TableScope::SetupImmutable
        } else {
            TableScope::InlinePerGroup
        };

        if (h1 & 0xC0) != 0 {
            return Err(Error::Corrupt("V4 adaptive reserved header_1 bits"));
        }
        let nctx = match h1 & 0x03 {
            0 => 4u8,
            1 => 8u8,
            2 => 16u8,
            _ => return Err(Error::Corrupt("V4 adaptive reserved nctx_code")),
        };
        let allow_runs = (h1 & 0x04) != 0;
        let cross_channel = (h1 & 0x08) != 0;
        let direct_u8 = (h1 & 0x10) != 0;
        let per_slot_predictors = (h1 & 0x20) != 0;

        if matches!(ctx_model, CtxModel::ClusteredRes | CtxModel::NorthOnly) && lanes != NL {
            return Err(Error::Corrupt("V4 adaptive model requires 16 lanes"));
        }
        if ctx_model == CtxModel::NorthOnly && nctx != 4 {
            return Err(Error::Corrupt("V4 NorthOnly requires nctx == 4"));
        }
        if direct_u8 && (allow_runs || max_depth > 8) {
            return Err(Error::Corrupt(
                "V4 direct_u8 requires <=8b slots and !allow_runs",
            ));
        }

        let (k, m, rk, rm) = if direct_u8 {
            (0, 0, 0, 0)
        } else {
            let k = r.u8()?;
            let m = r.u8()?;
            if k > 16 || m > 4 || u32::from(k) > max_depth {
                return Err(Error::Corrupt("V4 adaptive bad token_params"));
            }
            if max_depth >= u32::from(m) && k < m {
                return Err(Error::Corrupt("V4 adaptive token k < m"));
            }
            let (rk, rm) = if allow_runs {
                let rk = r.u8()?;
                let rm = r.u8()?;
                if rk > 16 || rm > 4 || rk < rm {
                    return Err(Error::Corrupt("V4 adaptive bad run token_params"));
                }
                (rk, rm)
            } else {
                (0, 0)
            };
            // Verify every coded slot's alphabet fits in 1..=256 symbols.
            for &bits in &layout.slot_bits {
                let tc = if allow_runs {
                    TokenCfg::new(
                        u32::from(k),
                        u32::from(m),
                        bits,
                        u32::from(rk),
                        u32::from(rm),
                    )
                } else {
                    TokenCfg::new(u32::from(k), u32::from(m), bits, u32::from(m), u32::from(m))
                };
                let asz = if allow_runs {
                    tc.alphabet()
                } else {
                    tc.value_tokens()
                };
                if asz == 0 || asz > 256 {
                    return Err(Error::Corrupt("V4 adaptive token alphabet > 256"));
                }
            }
            (k, m, rk, rm)
        };

        let (ctx_shift, thresh_mode, thresholds) = match ctx_model {
            CtxModel::NeighbourSum => {
                let shift = if max_depth > 16 {
                    let s = r.u8()?;
                    if s > 31 {
                        return Err(Error::Corrupt("V4 adaptive ctx_shift > 31"));
                    }
                    s
                } else {
                    0
                };
                (shift, 0, None)
            }
            CtxModel::ClusteredRes => {
                let shift = if max_depth > 8 {
                    let s = r.u8()?;
                    if s > 24 {
                        return Err(Error::Corrupt("V4 adaptive ClusteredRes ctx_shift > 24"));
                    }
                    s
                } else {
                    0
                };
                (shift, 0, None)
            }
            CtxModel::NorthOnly => {
                let mode = r.u8()?;
                match mode {
                    0 => (0, 0, None),
                    1 => {
                        let t0 = r.varint()?;
                        let t1 = r.varint()?;
                        let t2 = r.varint()?;
                        if !(t0 < t1 && t1 < t2 && t2 <= (1 << 24)) {
                            return Err(Error::Corrupt("V4 adaptive bad NorthOnly thresholds"));
                        }
                        (0, 1, Some([t0 as u32, t1 as u32, t2 as u32]))
                    }
                    _ => return Err(Error::Corrupt("V4 adaptive reserved thresh_mode")),
                }
            }
        };

        Ok(Self {
            ctx_model,
            log_m,
            pred_set,
            table_scope,
            nctx,
            allow_runs,
            cross_channel,
            direct_u8,
            per_slot_predictors,
            k,
            m,
            rk,
            rm,
            ctx_shift,
            thresh_mode,
            thresholds,
        })
    }

    /// Normative wire LUT size for this model across `num_slots` slots
    /// (zero for `InlinePerGroup` models).
    #[inline]
    fn wire_lut_bytes(&self, num_slots: usize) -> u128 {
        match self.table_scope {
            TableScope::SetupImmutable => {
                (num_slots as u128) * u128::from(self.nctx) * (1u128 << self.log_m) * 4
            }
            TableScope::InlinePerGroup => 0,
        }
    }

    /// Alphabet size and optional `run_cap_end` for slot with depth `bits`.
    fn slot_alphabet(&self, bits: u32) -> (usize, Option<usize>) {
        if self.direct_u8 {
            return (256, None);
        }
        if self.allow_runs {
            let tc = TokenCfg::new(
                u32::from(self.k),
                u32::from(self.m),
                bits,
                u32::from(self.rk),
                u32::from(self.rm),
            );
            (tc.alphabet() as usize, Some(crate::rans::run_cap_end(&tc)))
        } else {
            let tc = TokenCfg::new(
                u32::from(self.k),
                u32::from(self.m),
                bits,
                u32::from(self.m),
                u32::from(self.m),
            );
            (tc.value_tokens() as usize, None)
        }
    }

    /// Syntactically skip and validate `slot_tables` for any `SetupImmutable`
    /// model (admitted or unadmitted) so later models' syntax and the 2 MiB
    /// expanded LUT cap are checked before reporting `Unsupported`.
    fn validate_generic_slot_tables(
        &self,
        r: &mut ByteReader<'_>,
        layout: &Layout,
    ) -> Result<(), Error> {
        if self.table_scope != TableScope::SetupImmutable {
            return Ok(());
        }
        let m_total = 1u32 << self.log_m;
        for &bits in &layout.slot_bits {
            match self.ctx_model {
                CtxModel::NeighbourSum => {
                    if self.nctx == 4 {
                        let _ = nsum::read_ctx_map_n4(r)?;
                    } else {
                        let raw = r.bytes(CLASSES / 2)?;
                        for &b in raw {
                            if (b & 0x0f) >= self.nctx || (b >> 4) >= self.nctx {
                                return Err(BAD_ADAPTIVE);
                            }
                        }
                    }
                }
                CtxModel::ClusteredRes => {
                    let raw = r.bytes(cres::RAW_CLASSES / 2)?;
                    for &b in raw {
                        if (b & 0x0f) >= self.nctx || (b >> 4) >= self.nctx {
                            return Err(BAD_ADAPTIVE);
                        }
                    }
                }
                CtxModel::NorthOnly => {}
            }
            let (asz, run_cap_end) = self.slot_alphabet(bits);
            for _ in 0..self.nctx {
                freq::validate_freq_table(r, asz, m_total, false, run_cap_end)?;
            }
        }
        Ok(())
    }
}

/// Enumerated set of admitted V4 adaptive model profiles (Section 2.4).
///
/// Any syntactically valid `ModelHeader` outside this table is rejected with
/// `Error::Unsupported("V4 adaptive model profile")` at setup time before
/// allocating LUTs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AdmittedProfile {
    /// `P_NSUM_STD`: `NeighbourSum`, `log_m=10`, `nctx=4`, `Base7`, `SetupImmutable`,
    /// `allow_runs=1`, `direct_u8=0`, `per_slot_predictors=0`, V1 token params,
    /// all coded depths `1..=32` (including split 64-bit).
    NeighbourSumStd,
    /// `P_CRES_L8`: `ClusteredRes`, `log_m=8`, `nctx=8`, `Mod10`, `SetupImmutable`,
    /// `allow_runs=1`, `direct_u8=0`, `per_slot_predictors=1`, exact identity U8
    /// Gray/RGB/RGBA, `k in 3..=5, m=2, rk=k, rm=2`.
    ClusteredResL8,
    /// `P_CRES_L9`: `ClusteredRes`, `log_m=9`, `nctx in {8, 16}`, `Mod10`,
    /// `SetupImmutable`, `allow_runs=1`, `direct_u8=0`, `per_slot_predictors=1`,
    /// exact identity U8/U16/F16 Gray/RGB/RGBA (optional Const alpha),
    /// `k in 3..=5, m=2, rk=k, rm=2`, `ctx_shift == 0` (U8) or `0..=15` (U16/F16).
    ClusteredResL9,
    /// `P_NCTX_U8`: `NorthOnly`, `log_m=9`, `nctx=4`, `Nctx5`, `InlinePerGroup`,
    /// `allow_runs=0`, `cross_channel=0`, `direct_u8=1`, `per_slot_predictors=1`,
    /// `thresh_mode=0`, exact identity U8 Gray/RGB/RGBA.
    NorthOnlyU8,
    /// `P_NCTX_U16`: `NorthOnly`, `log_m=9`, `nctx=4`, `Nctx5`, `InlinePerGroup`,
    /// `allow_runs=0`, `cross_channel=0`, `direct_u8=0`, `per_slot_predictors=1`,
    /// `k=4, m=2`, `thresh_mode=0`, exact identity U16/F16 Gray/RGB/RGBA.
    NorthOnlyU16,
}

impl AdmittedProfile {
    fn admit(hdr: &ModelHeader, info: &ImageInfo, layout: &Layout) -> Option<Self> {
        let max_depth = layout.slot_bits.iter().copied().max().unwrap_or(0);
        if hdr.ctx_model == CtxModel::NeighbourSum
            && hdr.log_m == 10
            && hdr.nctx == 4
            && hdr.pred_set == PredSet::Base7
            && hdr.table_scope == TableScope::SetupImmutable
            && hdr.allow_runs
            && !hdr.direct_u8
            && !hdr.per_slot_predictors
        {
            let tc_max = TokenCfg::v1(u32::from(hdr.k), u32::from(hdr.m), max_depth);
            if tc_max.k == u32::from(hdr.k)
                && tc_max.m == u32::from(hdr.m)
                && tc_max.rk == u32::from(hdr.rk)
                && tc_max.rm == u32::from(hdr.rm)
            {
                return Some(Self::NeighbourSumStd);
            }
        }
        let cres_depth = info.sample.word_depth();
        let cres_sample_ok = matches!(
            info.sample,
            SampleType::U8 | SampleType::U16 | SampleType::F16
        );
        let cres_const_max = if cres_depth == 8 { 255u32 } else { 65535u32 };
        let cres_maps_ok = cres_sample_ok
            && !layout.is_near()
            && match info.channels {
                Channels::Gray => {
                    layout.maps.len() == 1
                        && layout.slot_bits.len() == 1
                        && layout.maps[0].is_identity(cres_depth)
                        && u32::from(layout.maps[0].bits) == cres_depth
                }
                Channels::Rgb => {
                    layout.maps.len() == 3
                        && layout.slot_bits.len() == 3
                        && layout
                            .maps
                            .iter()
                            .all(|m| m.is_identity(cres_depth) && u32::from(m.bits) == cres_depth)
                }
                Channels::Rgba => {
                    layout.maps.len() == 4
                        && layout.maps[..3]
                            .iter()
                            .all(|m| m.is_identity(cres_depth) && u32::from(m.bits) == cres_depth)
                        && ((layout.slot_bits.len() == 4
                            && layout.maps[3].is_identity(cres_depth)
                            && u32::from(layout.maps[3].bits) == cres_depth)
                            || (layout.slot_bits.len() == 3
                                && layout.maps[3].mode == crate::mapping::MapMode::Const
                                && layout.maps[3].bits == 0
                                && layout.maps[3].value <= cres_const_max))
                }
                _ => false,
            };
        if hdr.ctx_model == CtxModel::ClusteredRes
            && hdr.pred_set == PredSet::Mod10
            && hdr.table_scope == TableScope::SetupImmutable
            && hdr.allow_runs
            && !hdr.direct_u8
            && hdr.per_slot_predictors
            && matches!(hdr.k, 3..=5)
            && hdr.m == 2
            && hdr.rk == hdr.k
            && hdr.rm == 2
            && cres_maps_ok
            && hdr.cross_channel == (layout.color_slots >= 3)
        {
            if info.sample == SampleType::U8
                && hdr.ctx_shift == 0
                && hdr.log_m == 8
                && hdr.nctx == 8
            {
                return Some(Self::ClusteredResL8);
            }
            let shift_ok = if info.sample == SampleType::U8 {
                hdr.ctx_shift == 0
            } else {
                hdr.ctx_shift <= 15
            };
            if shift_ok && hdr.log_m == 9 && matches!(hdr.nctx, 8 | 16) {
                return Some(Self::ClusteredResL9);
            }
        }
        if hdr.ctx_model == CtxModel::NorthOnly
            && hdr.log_m == 9
            && hdr.nctx == 4
            && hdr.pred_set == PredSet::Nctx5
            && hdr.table_scope == TableScope::InlinePerGroup
            && !hdr.allow_runs
            && !hdr.cross_channel
            && hdr.per_slot_predictors
            && hdr.thresh_mode == 0
            && !layout.is_near()
            && nctx::supports_format(info.channels, info.sample)
        {
            let depth = info.sample.word_depth();
            let nch = info.channels.count();
            let ident_ok = layout.maps.len() == nch
                && layout.slot_bits.len() == nch
                && layout
                    .maps
                    .iter()
                    .all(|m| m.is_identity(depth) && u32::from(m.bits) == depth);
            if ident_ok {
                if info.sample == SampleType::U8 && hdr.direct_u8 {
                    return Some(Self::NorthOnlyU8);
                }
                if matches!(info.sample, SampleType::U16 | SampleType::F16)
                    && !hdr.direct_u8
                    && hdr.k == 4
                    && hdr.m == 2
                {
                    return Some(Self::NorthOnlyU16);
                }
            }
        }
        None
    }
}

/// One decoded, admitted model inside [`AdaptiveModelTable`].
pub(crate) enum AdaptiveModel {
    NeighbourSumStd(nsum::NsumModel),
    ClusteredRes(cres::CresModel),
    NorthOnlyU8,
    NorthOnlyU16,
}

impl AdaptiveModel {
    #[inline]
    pub(crate) fn ctx_model(&self) -> CtxModel {
        match self {
            Self::NeighbourSumStd(_) => CtxModel::NeighbourSum,
            Self::ClusteredRes(_) => CtxModel::ClusteredRes,
            Self::NorthOnlyU8 | Self::NorthOnlyU16 => CtxModel::NorthOnly,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn profile(&self) -> AdmittedProfile {
        match self {
            Self::NeighbourSumStd(_) => AdmittedProfile::NeighbourSumStd,
            Self::ClusteredRes(md) => {
                if md.slots[0].dec.is_m8() {
                    AdmittedProfile::ClusteredResL8
                } else {
                    AdmittedProfile::ClusteredResL9
                }
            }
            Self::NorthOnlyU8 => AdmittedProfile::NorthOnlyU8,
            Self::NorthOnlyU16 => AdmittedProfile::NorthOnlyU16,
        }
    }

    #[inline]
    pub(crate) fn supports_inter(&self) -> bool {
        matches!(self, Self::NeighbourSumStd(_))
    }
}

/// Immutable V4 Adaptive Model Table retained in setup (`H_ADAPTIVE_MODELS`).
pub(crate) struct AdaptiveModelTable {
    pub(crate) per_slot_select: bool,
    pub(crate) allow_const_slot: bool,
    pub(crate) models: Vec<AdaptiveModel>,
    pub(crate) wire_bytes: usize,
    pub(crate) expanded_lut_bytes: u128,
    #[allow(dead_code)]
    pub(crate) retained_bytes: u128,
}

/// Pass-1 inspection result computed without allocating any LUTs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TablePlan {
    pub(crate) per_slot_select: bool,
    pub(crate) allow_const_slot: bool,
    pub(crate) model_count: usize,
    pub(crate) expanded_lut_bytes: u128,
    pub(crate) retained_bytes: u128,
    #[allow(dead_code)]
    pub(crate) setup_work_units: u128,
}

impl AdaptiveModelTable {
    /// Pass 1: validate syntax, reserved bits, active 2 MiB expanded LUT cap,
    /// enumerated profile admission, and exact trailing-byte framing with ZERO
    /// LUT allocation.
    pub(crate) fn inspect_and_plan(
        raw: &[u8],
        info: &ImageInfo,
        layout: &Layout,
        lanes: usize,
    ) -> Result<TablePlan, Error> {
        if raw.is_empty() || raw.len() > MAX_ADAPTIVE_TABLE_BYTES {
            return Err(Error::Corrupt("V4 adaptive model table length"));
        }
        let ns = layout.slot_bits.len();
        if ns == 0 || ns > MAX_SLOTS {
            return Err(BAD_ADAPTIVE);
        }
        let mut r = ByteReader::new(raw);
        let table_flags = r.u8()?;
        if (table_flags & !TABLE_FLAGS_KNOWN) != 0 {
            return Err(Error::Corrupt("V4 adaptive reserved table_flags"));
        }
        let per_slot_select = (table_flags & TABLE_FLAG_PER_SLOT_SELECT) != 0;
        let allow_const_slot = (table_flags & TABLE_FLAG_ALLOW_CONST_SLOT) != 0;

        let model_count = usize::from(r.u8()?);
        if model_count == 0 || model_count > MAX_MODEL_COUNT {
            return Err(Error::Corrupt("V4 adaptive model_count out of range"));
        }

        let mut expanded_lut_bytes = 0u128;
        let mut retained_bytes = core::mem::size_of::<Self>() as u128;
        let mut any_unadmitted = false;
        let mut all_north_only = true;

        for _ in 0..model_count {
            let hdr = ModelHeader::parse(&mut r, layout, lanes)?;
            let wire_lut = hdr.wire_lut_bytes(ns);
            expanded_lut_bytes = expanded_lut_bytes
                .checked_add(wire_lut)
                .ok_or(Error::Corrupt("V4 adaptive setup LUT budget overflow"))?;
            if expanded_lut_bytes > MAX_EXPANDED_LUT_BYTES {
                return Err(Error::Corrupt("V4 adaptive setup LUT budget exceeded"));
            }
            match AdmittedProfile::admit(&hdr, info, layout) {
                Some(AdmittedProfile::NeighbourSumStd) => {
                    all_north_only = false;
                    nsum::validate_slot_tables(&mut r, layout, hdr.k, hdr.m)?;
                    retained_bytes = retained_bytes
                        .checked_add(nsum::retained_bytes(ns))
                        .ok_or(Error::TooLarge)?;
                }
                Some(AdmittedProfile::ClusteredResL8 | AdmittedProfile::ClusteredResL9) => {
                    all_north_only = false;
                    cres::validate_slot_tables(&mut r, layout, hdr.log_m, hdr.nctx, hdr.k)?;
                    retained_bytes = retained_bytes
                        .checked_add(cres::retained_bytes(ns, hdr.log_m))
                        .ok_or(Error::TooLarge)?;
                }
                Some(AdmittedProfile::NorthOnlyU8 | AdmittedProfile::NorthOnlyU16) => {
                    // InlinePerGroup: no setup slot tables or setup LUTs.
                }
                None => {
                    all_north_only = false;
                    any_unadmitted = true;
                    hdr.validate_generic_slot_tables(&mut r, layout)?;
                }
            }
        }
        if r.remaining() != 0 {
            return Err(Error::Corrupt("V4 adaptive model table trailing bytes"));
        }
        if allow_const_slot && !all_north_only {
            return Err(Error::Unsupported(
                "V4 adaptive model constant-slot shortcut",
            ));
        }
        if any_unadmitted {
            return Err(Error::Unsupported("V4 adaptive model profile"));
        }

        let setup_work_units = (raw.len() as u128 + 1)
            .checked_add(expanded_lut_bytes / 1024)
            .ok_or(Error::TooLarge)?;
        Ok(TablePlan {
            per_slot_select,
            allow_const_slot,
            model_count,
            expanded_lut_bytes,
            retained_bytes,
            setup_work_units,
        })
    }

    /// Parse an `adaptive_table` payload: validates syntax, caps, and profile
    /// admission, charges `admission.v4_model_bytes(...)` before allocating any
    /// LUT, then fallibly constructs all setup decode tables.
    pub(crate) fn parse<A: Admission + ?Sized>(
        raw: &[u8],
        info: &ImageInfo,
        layout: &Layout,
        lanes: usize,
        admission: &A,
    ) -> Result<Self, Error> {
        let plan = Self::inspect_and_plan(raw, info, layout, lanes)?;
        admission.v4_model_bytes(plan.retained_bytes)?;
        admission.check()?;

        let mut r = ByteReader::new(raw);
        let _table_flags = r.u8()?;
        let _model_count = r.u8()?;

        let mut models = Vec::new();
        models
            .try_reserve_exact(plan.model_count)
            .map_err(|_| Error::TooLarge)?;

        for _ in 0..plan.model_count {
            admission.check()?;
            let hdr = ModelHeader::parse(&mut r, layout, lanes)?;
            let profile = AdmittedProfile::admit(&hdr, info, layout)
                .ok_or(Error::Unsupported("V4 adaptive model profile"))?;
            match profile {
                AdmittedProfile::NeighbourSumStd => {
                    let md = nsum::parse_slot_tables(
                        &mut r,
                        layout,
                        hdr.k,
                        hdr.m,
                        hdr.rk,
                        hdr.rm,
                        hdr.cross_channel,
                        hdr.ctx_shift,
                    )?;
                    models.push(AdaptiveModel::NeighbourSumStd(md));
                }
                AdmittedProfile::ClusteredResL8 | AdmittedProfile::ClusteredResL9 => {
                    let md = cres::parse_slot_tables(
                        &mut r,
                        layout,
                        hdr.log_m,
                        hdr.nctx,
                        hdr.k,
                        hdr.ctx_shift,
                    )?;
                    models.push(AdaptiveModel::ClusteredRes(md));
                }
                AdmittedProfile::NorthOnlyU8 => {
                    models.push(AdaptiveModel::NorthOnlyU8);
                }
                AdmittedProfile::NorthOnlyU16 => {
                    models.push(AdaptiveModel::NorthOnlyU16);
                }
            }
        }
        if r.remaining() != 0 {
            return Err(Error::Corrupt("V4 adaptive model table trailing bytes"));
        }

        Ok(Self {
            per_slot_select: plan.per_slot_select,
            allow_const_slot: plan.allow_const_slot,
            models,
            wire_bytes: raw.len(),
            expanded_lut_bytes: plan.expanded_lut_bytes,
            retained_bytes: plan.retained_bytes,
        })
    }

    /// Setup work units per Section 5.3: `adaptive_table_len + 1 + lut_bytes / 1024`.
    #[inline]
    pub(crate) fn setup_work_units(&self) -> u128 {
        (self.wire_bytes as u128 + 1) + (self.expanded_lut_bytes / 1024)
    }

    #[inline]
    pub(crate) fn has_nsum(&self) -> bool {
        self.models
            .iter()
            .any(|m| matches!(m, AdaptiveModel::NeighbourSumStd(_)))
    }

    #[inline]
    pub(crate) fn has_cres(&self) -> bool {
        self.models
            .iter()
            .any(|m| matches!(m, AdaptiveModel::ClusteredRes(_)))
    }

    #[inline]
    pub(crate) fn has_nctx(&self) -> bool {
        self.models
            .iter()
            .any(|m| matches!(m, AdaptiveModel::NorthOnlyU8 | AdaptiveModel::NorthOnlyU16))
    }

    #[inline]
    pub(crate) fn supports_inter(&self) -> bool {
        self.models.iter().any(AdaptiveModel::supports_inter)
    }

    /// Peek past `model_select` to detect a Tag 0 special stripe (`PAL_STRIPE`,
    /// `bilevel::STRIPE/PAL`, `template::STRIPE/SHARED` in `0x80..=0x84`).
    ///
    /// Special stripes must use canonical `model_id = 0` on all slots and
    /// return `Ok(Some(body_from_decor))` for `v1::rectangle_into_strided_with_scratch`.
    pub(crate) fn split_special_stripe<'a>(
        &self,
        num_slots: usize,
        bytes: &'a [u8],
    ) -> Result<Option<&'a [u8]>, Error> {
        let mut r = ByteReader::new(bytes);
        let slot_ids =
            read_model_select(&mut r, self.models.len(), self.per_slot_select, num_slots)?;
        let decor = *bytes
            .get(r.pos)
            .ok_or(Error::Corrupt("truncated V4 adaptive group"))?;
        if matches!(
            decor,
            crate::v1::PAL_STRIPE
                | crate::bilevel::STRIPE
                | crate::bilevel::PAL
                | crate::template::STRIPE
                | crate::template::SHARED
        ) {
            if slot_ids[..num_slots].iter().any(|&id| id != 0) {
                return Err(Error::Corrupt(
                    "V4 adaptive special stripe requires model_id 0",
                ));
            }
            return Ok(Some(&bytes[r.pos..]));
        }
        Ok(None)
    }

    /// Decode one kind-59 Adaptive rANS group (tag 0 body when `H_ADAPTIVE_MODELS == 1`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_group(
        &self,
        info: &ImageInfo,
        layout: &Layout,
        om: &OutMap,
        lanes: usize,
        adaptive_color_allowed: bool,
        (width, rows): (usize, usize),
        bytes: &[u8],
        output: &mut [u8],
        stride: usize,
        inter: bool,
        check_row: &dyn Fn() -> Result<(), Error>,
        core: &mut NumericCore,
    ) -> Result<(), Error> {
        let ns = layout.slot_channel.len();
        if ns == 0 || ns > MAX_SLOTS || self.models.is_empty() {
            return Err(BAD_ADAPTIVE);
        }
        let mut r = ByteReader::new(bytes);
        let slot_ids = read_model_select(&mut r, self.models.len(), self.per_slot_select, ns)?;
        let first_family = self.models[usize::from(slot_ids[0])].ctx_model();
        for &id in &slot_ids[1..ns] {
            if self.models[usize::from(id)].ctx_model() != first_family {
                return Err(Error::Unsupported(
                    "V4 adaptive mixed-family slots in group",
                ));
            }
        }
        if inter
            && slot_ids[..ns]
                .iter()
                .any(|&id| !self.models[usize::from(id)].supports_inter())
        {
            return Err(Error::Unsupported("V4 alternate reference groups"));
        }

        match first_family {
            CtxModel::NeighbourSum => {
                let first_ref = match &self.models[usize::from(slot_ids[0])] {
                    AdaptiveModel::NeighbourSumStd(md) => &md.slots[0],
                    _ => unreachable!("checked uniform family"),
                };
                let mut slot_models = [first_ref; MAX_SLOTS];
                for (s, dst) in slot_models.iter_mut().enumerate().take(ns) {
                    match &self.models[usize::from(slot_ids[s])] {
                        AdaptiveModel::NeighbourSumStd(md) => *dst = &md.slots[s],
                        _ => unreachable!("checked uniform family"),
                    }
                }
                nsum::decode_group_after_select(
                    &mut r,
                    info,
                    layout,
                    om,
                    lanes,
                    adaptive_color_allowed,
                    &slot_models[..ns],
                    (width, rows),
                    output,
                    stride,
                    inter,
                    check_row,
                    core,
                )
            }
            CtxModel::ClusteredRes => {
                if ns > 4 {
                    return Err(BAD_ADAPTIVE);
                }
                let first_ref = match &self.models[usize::from(slot_ids[0])] {
                    AdaptiveModel::ClusteredRes(md) => &md.slots[0],
                    _ => unreachable!("checked uniform family"),
                };
                let mut slot_models = [first_ref; 4];
                for (s, dst) in slot_models.iter_mut().enumerate().take(ns) {
                    match &self.models[usize::from(slot_ids[s])] {
                        AdaptiveModel::ClusteredRes(md) => *dst = &md.slots[s],
                        _ => unreachable!("checked uniform family"),
                    }
                }
                cres::decode_group_after_select(
                    &mut r,
                    info,
                    layout,
                    adaptive_color_allowed,
                    &slot_models[..ns],
                    (width, rows),
                    output,
                    stride,
                    core.cres_scratch(),
                    check_row,
                )
            }
            CtxModel::NorthOnly => nctx::decode_group_after_select(
                (width, rows),
                info.channels,
                info.sample,
                &mut r,
                output,
                stride,
                core.nctx_scratch(),
                adaptive_color_allowed,
                self.allow_const_slot,
                check_row,
            ),
        }
    }
}

/// Read step 1 (`model_select`) of a V4 Adaptive rANS group (Section 2.6).
pub(crate) fn read_model_select(
    r: &mut ByteReader<'_>,
    model_count: usize,
    per_slot_select: bool,
    num_slots: usize,
) -> Result<[u8; MAX_SLOTS], Error> {
    if model_count == 0 || model_count > MAX_MODEL_COUNT || num_slots == 0 || num_slots > MAX_SLOTS
    {
        return Err(BAD_ADAPTIVE);
    }
    let mut out = [0u8; MAX_SLOTS];
    if model_count == 1 {
        return Ok(out);
    }
    if !per_slot_select {
        let id = r.var_usize()?;
        if id >= model_count {
            return Err(Error::Corrupt("V4 adaptive model_id out of range"));
        }
        out[..num_slots].fill(id as u8);
    } else if model_count <= 4 && num_slots <= 4 {
        let b = r.u8()?;
        let used_mask: u8 = if num_slots == 4 {
            0xFF
        } else {
            (1u8 << (2 * num_slots)) - 1
        };
        if (b & !used_mask) != 0 {
            return Err(Error::Corrupt(
                "V4 adaptive nonzero unused model_select bits",
            ));
        }
        for (s, dst) in out.iter_mut().take(num_slots).enumerate() {
            let id = (b >> (2 * s)) & 3;
            if usize::from(id) >= model_count {
                return Err(Error::Corrupt("V4 adaptive model_id out of range"));
            }
            *dst = id;
        }
    } else {
        let raw = r.bytes(num_slots)?;
        for (dst, &id) in out.iter_mut().take(num_slots).zip(raw) {
            if usize::from(id) >= model_count {
                return Err(Error::Corrupt("V4 adaptive model_id out of range"));
            }
            *dst = id;
        }
    }
    Ok(out)
}

/// Exact byte length of `model_select` for the given `(model_count, per_slot_select, num_slots)`.
#[cfg(feature = "encode")]
#[inline]
pub(crate) const fn model_select_bytes(
    model_count: usize,
    per_slot_select: bool,
    num_slots: usize,
) -> usize {
    if model_count <= 1 {
        0
    } else if !per_slot_select || (model_count <= 4 && num_slots <= 4) {
        1
    } else {
        num_slots
    }
}

/// Write step 1 (`model_select`) of a V4 Adaptive rANS group (Section 2.6).
#[cfg(feature = "encode")]
pub(crate) fn write_model_select(
    model_count: usize,
    per_slot_select: bool,
    num_slots: usize,
    slot_model_ids: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    if model_count == 0
        || model_count > MAX_MODEL_COUNT
        || num_slots == 0
        || num_slots > MAX_SLOTS
        || slot_model_ids.len() < num_slots
    {
        return Err(Error::InvalidInput("V4 adaptive model_select shape"));
    }
    if model_count == 1 {
        if slot_model_ids[..num_slots].iter().any(|&id| id != 0) {
            return Err(Error::InvalidInput("V4 adaptive model_id >= model_count"));
        }
        return Ok(());
    }
    if !per_slot_select {
        let id = slot_model_ids[0];
        if usize::from(id) >= model_count
            || slot_model_ids[..num_slots].iter().any(|&other| other != id)
        {
            return Err(Error::InvalidInput(
                "V4 adaptive per_slot_select=0 requires uniform slot model_id",
            ));
        }
        put_varint(out, u64::from(id));
    } else if model_count <= 4 && num_slots <= 4 {
        let mut packed = 0u8;
        for (s, &id) in slot_model_ids[..num_slots].iter().enumerate() {
            if usize::from(id) >= model_count {
                return Err(Error::InvalidInput("V4 adaptive model_id >= model_count"));
            }
            packed |= (id & 3) << (2 * s);
        }
        out.push(packed);
    } else {
        for &id in &slot_model_ids[..num_slots] {
            if usize::from(id) >= model_count {
                return Err(Error::InvalidInput("V4 adaptive model_id >= model_count"));
            }
            out.push(id);
        }
    }
    Ok(())
}

/// Build a V4 standalone lossless setup head carrying `H_ADAPTIVE_MODELS`,
/// identity U8/U16/F16 channel maps (with optional `MapMode::Const` on RGBA alpha),
/// optional standalone `pal_model_bytes` (`H_PALETTE`), optional `records_bytes`
/// (`H_RECORDS`), `adaptive_blob` (already prefixed with `adaptive_table_len`),
/// and optional `zstd_shared` (`H_ZSTD_DICT`).
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_adaptive_identity_head(
    info: &ImageInfo,
    present: u64,
    lanes: u8,
    stripe_rows: usize,
    columns: usize,
    const_alpha: Option<u16>,
    pal_model_bytes: Option<&[u8]>,
    records_bytes: Option<&[u8]>,
    adaptive_blob: &[u8],
    zstd_shared: Option<&[u8]>,
) -> Vec<u8> {
    let nch = info.channels.count();
    let depth = info.sample.word_depth() as u8;
    let mut head = Vec::with_capacity(
        24 + nch * 4
            + pal_model_bytes.map_or(0, <[u8]>::len)
            + records_bytes.map_or(0, <[u8]>::len)
            + adaptive_blob.len()
            + zstd_shared.map_or(0, <[u8]>::len),
    );
    put_varint(&mut head, present);
    head.push(lanes);
    put_varint(&mut head, stripe_rows as u64);
    put_varint(&mut head, columns as u64);
    for c in 0..nch {
        if c == 3
            && info.channels == Channels::Rgba
            && let Some(a) = const_alpha
        {
            head.push(crate::mapping::MapMode::Const as u8);
            head.push(0);
            head.extend_from_slice(&a.to_le_bytes());
        } else {
            head.extend_from_slice(&[crate::mapping::MapMode::Lsb as u8, depth, 0, 0]);
        }
    }
    if let Some(pmb) = pal_model_bytes {
        put_varint(&mut head, pmb.len() as u64);
        head.extend_from_slice(pmb);
    }
    if let Some(rec) = records_bytes {
        put_varint(&mut head, rec.len() as u64);
        head.extend_from_slice(rec);
    }
    head.extend_from_slice(adaptive_blob);
    if let Some(sb) = zstd_shared {
        head.extend_from_slice(sb);
    }
    head
}

/// Convenience wrapper of [`build_adaptive_identity_head`] for U8 callers.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_adaptive_u8_head(
    info: &ImageInfo,
    present: u64,
    lanes: u8,
    stripe_rows: usize,
    columns: usize,
    const_alpha: Option<u8>,
    pal_model_bytes: Option<&[u8]>,
    records_bytes: Option<&[u8]>,
    adaptive_blob: &[u8],
    zstd_shared: Option<&[u8]>,
) -> Vec<u8> {
    build_adaptive_identity_head(
        info,
        present,
        lanes,
        stripe_rows,
        columns,
        const_alpha.map(u16::from),
        pal_model_bytes,
        records_bytes,
        adaptive_blob,
        zstd_shared,
    )
}

/// Extract an ordered `MapMode::Const` alpha value (for `Channels::Rgba` U8/U16/F16)
/// directly from a baseline V4/V1 setup head, without re-scanning image pixels.
#[cfg(feature = "encode")]
pub(crate) fn extract_const_alpha(info: &ImageInfo, baseline_head: &[u8]) -> Option<u16> {
    use crate::mapping::MapMode;
    if info.channels != Channels::Rgba
        || !matches!(
            info.sample,
            SampleType::U8 | SampleType::U16 | SampleType::F16
        )
    {
        return None;
    }
    let mut r = ByteReader::new(baseline_head);
    let _present = r.varint().ok()?;
    let _lanes = r.u8().ok()?;
    let _hs = r.var_usize().ok()?;
    let _gcols = r.var_usize().ok()?;
    let _rgb = r.bytes(3 * 4).ok()?;
    let mode = MapMode::from_u8(r.u8().ok()?)?;
    let bits = r.u8().ok()?;
    let val = u16::from_le_bytes(r.bytes(2).ok()?.try_into().ok()?);
    let max_val = (1u32 << info.sample.word_depth()) - 1;
    if mode == MapMode::Const && bits == 0 && u32::from(val) <= max_val {
        Some(val)
    } else {
        None
    }
}

/// Extracted U8 baseline head components ready to merge into a unified
/// `H_ADAPTIVE_MODELS` setup head (preserving optional `MapMode::Const` alpha,
/// `P_NSUM_STD` slot models, `H_PALETTE` index model, and `H_RECORDS` tables).
#[cfg(feature = "encode")]
pub(crate) struct BaselineU8Head {
    pub(crate) layout: Layout,
    pub(crate) const_alpha: Option<u8>,
    pub(crate) nsum_models: Vec<crate::rans::Model>,
    pub(crate) pal_model_bytes: Option<Vec<u8>>,
    pub(crate) records_bytes: Option<Vec<u8>>,
}

/// Extract U8 baseline head components when the head uses 16 lanes, identity
/// 8-bit color maps (optionally `MapMode::Const` on RGBA alpha), and no
/// `H_QUICK` / `H_LAB_BANK` / `H_NEAR` bounds.
#[cfg(feature = "encode")]
pub(crate) fn extract_baseline_u8_head(
    info: &ImageInfo,
    baseline_head: &[u8],
) -> Option<BaselineU8Head> {
    use crate::mapping::{ChannelMap, MapMode};
    if info.sample != SampleType::U8
        || !matches!(
            info.channels,
            Channels::Gray | Channels::Rgb | Channels::Rgba
        )
    {
        return None;
    }
    let mut r = ByteReader::new(baseline_head);
    let present = r.varint().ok()?;
    let allowed = crate::v1::H_PALETTE | crate::v1::H_RECORDS;
    if present & !allowed != 0 {
        return None;
    }
    let lanes = r.u8().ok()? as usize;
    if lanes != NL {
        return None;
    }
    let _hs = r.var_usize().ok()?;
    let _gcols = r.var_usize().ok()?;
    let nch = info.channels.count();
    let mut maps = Vec::with_capacity(nch);
    let mut const_alpha = None;
    for c in 0..nch {
        let mode = MapMode::from_u8(r.u8().ok()?)?;
        let bits = r.u8().ok()?;
        let val = u32::from(u16::from_le_bytes(r.bytes(2).ok()?.try_into().ok()?));
        let cm = ChannelMap {
            mode,
            bits,
            value: val,
        };
        if c == 3
            && info.channels == Channels::Rgba
            && mode == MapMode::Const
            && bits == 0
            && val <= 255
        {
            const_alpha = Some(val as u8);
        } else if !cm.is_identity(8) || cm.bits != 8 {
            return None;
        }
        maps.push(cm);
    }
    let mlen = r.var_usize().ok()?;
    let mb = r.bytes(mlen).ok()?;
    let records_bytes = if present & crate::v1::H_RECORDS != 0 {
        let rlen = r.var_usize().ok()?;
        let rbytes = r.bytes(rlen).ok()?;
        let mut has_near = false;
        crate::parse::records::head_records_at(rbytes, |id, _, _| {
            if id == crate::v1::H_NEAR {
                has_near = true;
            }
            Ok(())
        })
        .ok()?;
        if has_near {
            return None;
        }
        Some(rbytes.to_vec())
    } else {
        None
    };
    if r.remaining() != 0 {
        return None;
    }
    let layout = Layout::new(info.channels, maps);
    let ns = layout.slot_bits.len();
    let mut br = crate::bits::BitReader::new(mb);
    let mut nsum_models = Vec::with_capacity(ns);
    for &bits in &layout.slot_bits {
        let md = crate::rans::Model::read(&mut br, bits, None).ok()?;
        nsum_models.push(md);
    }
    let pal_model_bytes = if present & crate::v1::H_PALETTE != 0 {
        let pal_md = crate::rans::Model::read(&mut br, 8, None).ok()?;
        let mut bw = crate::bits::BitWriter::new();
        pal_md.write(&mut bw, None);
        Some(bw.finish())
    } else {
        None
    };
    if br.overrun() {
        return None;
    }
    Some(BaselineU8Head {
        layout,
        const_alpha,
        nsum_models,
        pal_model_bytes,
        records_bytes,
    })
}

/// Serialize a framed `adaptive_table` payload (WITHOUT outer `adaptive_table_len`
/// varint) containing `models` (`P_NSUM_STD` definitions).
#[cfg(all(test, feature = "encode"))]
pub(crate) fn encode_nsum_table(
    layout: &Layout,
    model_sets: &[&[crate::rans::Model]],
    per_slot_select: bool,
) -> Result<Vec<u8>, Error> {
    if model_sets.is_empty() || model_sets.len() > MAX_MODEL_COUNT {
        return Err(Error::InvalidInput("V4 adaptive model_count out of range"));
    }
    let mut out = Vec::new();
    let flags = if per_slot_select {
        TABLE_FLAG_PER_SLOT_SELECT
    } else {
        0
    };
    out.push(flags);
    out.push(model_sets.len() as u8);
    for models in model_sets {
        nsum::write_nsum_model_def(layout, models, &mut out)?;
    }
    if out.len() > MAX_ADAPTIVE_TABLE_BYTES {
        return Err(Error::TooLarge);
    }
    Ok(out)
}
