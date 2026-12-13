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

// Wired into V4 container bit 7 (`H_ADAPTIVE_MODELS`) in Step C.2 when
// `ClusteredRes` replaces `H_RANS_V2`; remove this allow in Step C.2.
#![allow(dead_code)]

use alloc::vec::Vec;

use crate::coding_layout::{Layout, MAX_SLOTS};
use crate::parse::limits::Admission;
#[cfg(feature = "encode")]
use crate::put_varint;
use crate::rans::{CLASSES, NL};
use crate::tokens::TokenCfg;
use crate::v1::{NumericCore, OutMap};
use crate::{ByteReader, Error, ImageInfo};

pub(crate) mod freq;
pub(crate) mod nsum;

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
    pub(crate) thresh_mode: u8,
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
                    let raw = r.bytes(32)?;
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
}

impl AdmittedProfile {
    fn admit(hdr: &ModelHeader, layout: &Layout) -> Option<Self> {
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
        None
    }
}

/// One decoded, admitted model inside [`AdaptiveModelTable`].
pub(crate) enum AdaptiveModel {
    NeighbourSumStd(nsum::NsumModel),
}

impl AdaptiveModel {
    #[inline]
    pub(crate) fn ctx_model(&self) -> CtxModel {
        match self {
            Self::NeighbourSumStd(_) => CtxModel::NeighbourSum,
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn profile(&self) -> AdmittedProfile {
        match self {
            Self::NeighbourSumStd(_) => AdmittedProfile::NeighbourSumStd,
        }
    }

    #[inline]
    pub(crate) fn supports_inter(&self) -> bool {
        matches!(self, Self::NeighbourSumStd(_))
    }
}

/// Immutable V4 Adaptive Model Table retained in setup (`H_ADAPTIVE_MODELS`).
#[allow(dead_code)]
pub(crate) struct AdaptiveModelTable {
    pub(crate) per_slot_select: bool,
    pub(crate) allow_const_slot: bool,
    pub(crate) models: Vec<AdaptiveModel>,
    pub(crate) wire_bytes: usize,
    pub(crate) expanded_lut_bytes: u128,
    pub(crate) retained_bytes: u128,
}

/// Pass-1 inspection result computed without allocating any LUTs.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TablePlan {
    pub(crate) per_slot_select: bool,
    pub(crate) allow_const_slot: bool,
    pub(crate) model_count: usize,
    pub(crate) expanded_lut_bytes: u128,
    pub(crate) retained_bytes: u128,
    pub(crate) setup_work_units: u128,
}

impl AdaptiveModelTable {
    /// Pass 1: validate syntax, reserved bits, active 2 MiB expanded LUT cap,
    /// enumerated profile admission, and exact trailing-byte framing with ZERO
    /// LUT allocation.
    pub(crate) fn inspect_and_plan(
        raw: &[u8],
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

        for _ in 0..model_count {
            let hdr = ModelHeader::parse(&mut r, layout, lanes)?;
            let wire_lut = hdr.wire_lut_bytes(ns);
            expanded_lut_bytes = expanded_lut_bytes
                .checked_add(wire_lut)
                .ok_or(Error::Corrupt("V4 adaptive setup LUT budget overflow"))?;
            if expanded_lut_bytes > MAX_EXPANDED_LUT_BYTES {
                return Err(Error::Corrupt("V4 adaptive setup LUT budget exceeded"));
            }
            match AdmittedProfile::admit(&hdr, layout) {
                Some(AdmittedProfile::NeighbourSumStd) => {
                    nsum::validate_slot_tables(&mut r, layout, hdr.k, hdr.m)?;
                    retained_bytes = retained_bytes
                        .checked_add(nsum::retained_bytes(ns))
                        .ok_or(Error::TooLarge)?;
                }
                None => {
                    any_unadmitted = true;
                    hdr.validate_generic_slot_tables(&mut r, layout)?;
                }
            }
        }
        if r.remaining() != 0 {
            return Err(Error::Corrupt("V4 adaptive model table trailing bytes"));
        }
        if allow_const_slot {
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
        layout: &Layout,
        lanes: usize,
        admission: &A,
    ) -> Result<Self, Error> {
        let plan = Self::inspect_and_plan(raw, layout, lanes)?;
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
            let profile = AdmittedProfile::admit(&hdr, layout)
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
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn setup_work_units(&self) -> u128 {
        (self.wire_bytes as u128 + 1) + (self.expanded_lut_bytes / 1024)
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
        check_row: &impl Fn() -> Result<(), Error>,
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
                let mut refs: [Option<&crate::rans::DecModel>; MAX_SLOTS] = [None; MAX_SLOTS];
                for s in 0..ns {
                    match &self.models[usize::from(slot_ids[s])] {
                        AdaptiveModel::NeighbourSumStd(md) => {
                            refs[s] = Some(&md.slots[s]);
                        }
                    }
                }
                let mut slot_models = Vec::new();
                slot_models
                    .try_reserve_exact(ns)
                    .map_err(|_| Error::TooLarge)?;
                for slot in refs.iter().take(ns) {
                    slot_models.push(slot.unwrap());
                }
                nsum::decode_group_after_select(
                    &mut r,
                    info,
                    layout,
                    om,
                    lanes,
                    adaptive_color_allowed,
                    &slot_models,
                    (width, rows),
                    output,
                    stride,
                    inter,
                    check_row,
                    core,
                )
            }
            CtxModel::ClusteredRes | CtxModel::NorthOnly => {
                Err(Error::Unsupported("V4 adaptive model profile"))
            }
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

/// Serialize a framed `adaptive_table` payload (WITHOUT outer `adaptive_table_len`
/// varint) containing `models` (`P_NSUM_STD` definitions).
#[cfg(feature = "encode")]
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
