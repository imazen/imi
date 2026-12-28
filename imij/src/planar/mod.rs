//! Native IMI v1 planar images (`Feature::Planar = 21`, `HEADER_PLANAR = 33`, Option A `DATA`).
//!
//! Each plane is stored as an independent standard 1-channel V4 `DATA` payload
//! (`DirectoryPlacement::None` or `Front`), reusing every V4 lossless and 1-ch lossy coder
//! with zero swizzle or semi-planar bloat and 1:1 geometry/role/CICP parity with
//! `zenpixels 0.6.0`.

mod inter;

pub use inter::{PlanarFrameDecoder, PlanarFrameHeader, validate_planar_subrect};
#[cfg(feature = "encode")]
pub use inter::{PlanarFrameEncoder, PlanarSequenceEncoder};

use alloc::{vec, vec::Vec};

use crate::decode_resources::{DecodePolicy, DecodeSession};
use crate::parse::header::{Feature, Features, Header};
use crate::v4::DirectoryPlacement;
use crate::{
    AlphaMode, ByteReader, Channels, Cicp, Coding, Error, ImageInfo, Limits, ParametricCicp,
    SampleType,
};
#[cfg(feature = "encode")]
use crate::{Metadata, put_varint};

const FLAG_CROP_ORIGIN: u64 = 1 << 0;
const FLAG_CHROMA_SITING: u64 = 1 << 1;
const FLAG_PER_PLANE_CODING: u64 = 1 << 2;
const FLAGS_KNOWN: u64 = 0x07;

/// Chroma sample siting relative to luma (`HEADER_PLANAR` bit 1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum ChromaSiting {
    /// Unspecified siting (omitted on wire when bit 1 is clear).
    #[default]
    Unknown = 0,
    /// Center (`(0.5, 0.5)` — JPEG / MPEG-1).
    Center = 1,
    /// Left / co-sited horizontally (`(0.0, 0.5)` — MPEG-2 / BT.709 / H.264 default).
    Left = 2,
    /// Top-left / co-sited both axes (`(0.0, 0.0)` — BT.2020 / HEVC type 2).
    TopLeft = 3,
    /// Top (`(0.5, 0.0)`).
    Top = 4,
    /// Bottom-left (`(0.0, 1.0)`).
    BottomLeft = 5,
    /// Bottom (`(0.5, 1.0)`).
    Bottom = 6,
}

impl ChromaSiting {
    fn from_present_wire(byte: u8) -> Result<Self, Error> {
        Ok(match byte {
            1 => Self::Center,
            2 => Self::Left,
            3 => Self::TopLeft,
            4 => Self::Top,
            5 => Self::BottomLeft,
            6 => Self::Bottom,
            _ => return Err(Error::Corrupt("invalid planar chroma siting")),
        })
    }
}

/// Wire plane role in `HEADER_PLANAR = 33` (zero semi-planar `CbCr`/`CrCb` variants).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PlanarRole {
    Y,
    Cb,
    Cr,
    R,
    G,
    B,
    Cyan,
    Magenta,
    Yellow,
    Key,
    Alpha,
    Generic(u16),
}

impl PlanarRole {
    /// Wire `role_kind` discriminant (`0..=11`).
    #[must_use]
    pub const fn wire_kind(self) -> u8 {
        match self {
            Self::Y => 0,
            Self::Cb => 1,
            Self::Cr => 2,
            Self::R => 3,
            Self::G => 4,
            Self::B => 5,
            Self::Cyan => 6,
            Self::Magenta => 7,
            Self::Yellow => 8,
            Self::Key => 9,
            Self::Alpha => 10,
            Self::Generic(_) => 11,
        }
    }

    /// `generic_id` for `Generic(id)`, or `0` for all named roles.
    #[must_use]
    pub const fn generic_id(self) -> u16 {
        match self {
            Self::Generic(id) => id,
            _ => 0,
        }
    }

    const fn family(self) -> u8 {
        match self {
            Self::Y | Self::Cb | Self::Cr => 1,
            Self::R | Self::G | Self::B => 2,
            Self::Cyan | Self::Magenta | Self::Yellow | Self::Key => 3,
            Self::Alpha | Self::Generic(_) => 0,
        }
    }
}

/// Specification of one plane in `HEADER_PLANAR = 33`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlaneSpec {
    role: PlanarRole,
    sample: SampleType,
    sig_bits: u8,
    hx: u8,
    vy: u8,
    coding: Option<Coding>,
    lossy_color: Option<crate::LossyColor>,
}

impl PlaneSpec {
    /// Full-resolution `(1, 1)` plane using full storage depth.
    #[must_use]
    pub const fn new(role: PlanarRole, sample: SampleType) -> Self {
        Self {
            role,
            sample,
            sig_bits: 0,
            hx: 1,
            vy: 1,
            coding: None,
            lossy_color: None,
        }
    }

    /// Set horizontal and vertical subsampling divisors (`>= 1`).
    #[must_use]
    pub const fn with_subsampling(mut self, hx: u8, vy: u8) -> Self {
        self.hx = hx;
        self.vy = vy;
        self
    }

    /// Set right-aligned significant integer bit depth (`0` or `sample.depth()` means full depth).
    #[must_use]
    pub fn with_significant_bits(mut self, bits: u8) -> Self {
        self.sig_bits = if bits as u32 == self.sample.depth() {
            0
        } else {
            bits
        };
        self
    }

    /// Explicitly set per-plane coding (`Lossless` or `Lossy`), enabling `HEADER_PLANAR` bit 2.
    #[must_use]
    pub const fn with_coding(mut self, coding: Coding) -> Self {
        self.coding = Some(coding);
        if matches!(coding, Coding::Lossless) {
            self.lossy_color = None;
        }
        self
    }

    /// Explicitly set per-plane lossy color space (`Xyb` or `QYbr`), enabling `HEADER_PLANAR` bit 2.
    #[must_use]
    pub const fn with_lossy_color(mut self, color: crate::LossyColor) -> Self {
        self.coding = Some(Coding::Lossy);
        self.lossy_color = Some(color);
        self
    }

    #[must_use]
    pub const fn role(self) -> PlanarRole {
        self.role
    }

    #[must_use]
    pub const fn sample(self) -> SampleType {
        self.sample
    }

    /// Raw wire `sig_bits` (`0` = full sample depth, else `1..sample.depth()`).
    #[must_use]
    pub const fn significant_bits(self) -> u8 {
        self.sig_bits
    }

    /// Effective bit depth of this plane (`sample.depth()` when `sig_bits == 0`).
    #[must_use]
    pub fn effective_bits(self) -> u8 {
        if self.sig_bits == 0 {
            self.sample.depth() as u8
        } else {
            self.sig_bits
        }
    }

    #[must_use]
    pub const fn hx(self) -> u8 {
        self.hx
    }

    #[must_use]
    pub const fn vy(self) -> u8 {
        self.vy
    }

    #[must_use]
    pub const fn coding(self) -> Option<Coding> {
        self.coding
    }

    #[must_use]
    pub const fn lossy_color(self) -> Option<crate::LossyColor> {
        self.lossy_color
    }

    /// Compare layout identity (excluding per-plane coding, which may vary between frames).
    pub(crate) const fn same_layout(self, other: Self) -> bool {
        self.role.wire_kind() == other.role.wire_kind()
            && self.role.generic_id() == other.role.generic_id()
            && self.sample as u8 == other.sample as u8
            && self.sig_bits == other.sig_bits
            && self.hx == other.hx
            && self.vy == other.vy
    }
}

/// Complete planar image declaration carried by V4 outer header + `HEADER_PLANAR = 33`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlanarInfo {
    width: u32,
    height: u32,
    crop_origin: (u32, u32),
    chroma_siting: ChromaSiting,
    planes: Vec<PlaneSpec>,
    per_plane_coding: bool,
    cicp: Cicp,
    parametric_cicp: Option<ParametricCicp>,
    alpha_mode: AlphaMode,
}

impl PlanarInfo {
    /// Construct a planar image description with default CICP for its plane family.
    #[must_use]
    pub fn new(width: u32, height: u32, planes: Vec<PlaneSpec>) -> Self {
        let per_plane_coding = planes.iter().any(|p| p.coding.is_some());
        let cicp = default_cicp_for_planes(&planes);
        Self {
            width,
            height,
            crop_origin: (0, 0),
            chroma_siting: ChromaSiting::Unknown,
            planes,
            per_plane_coding,
            cicp,
            parametric_cicp: None,
            alpha_mode: AlphaMode::Straight,
        }
    }

    /// Set non-zero subsampled crop origin `(ox, oy)` (`HEADER_PLANAR` bit 0).
    #[must_use]
    pub const fn with_crop_origin(mut self, ox: u32, oy: u32) -> Self {
        self.crop_origin = (ox, oy);
        self
    }

    /// Set chroma siting (`HEADER_PLANAR` bit 1 when `!= Unknown`).
    #[must_use]
    pub const fn with_chroma_siting(mut self, siting: ChromaSiting) -> Self {
        self.chroma_siting = siting;
        self
    }

    /// Set header CICP tuple.
    #[must_use]
    pub const fn with_cicp(mut self, cicp: Cicp) -> Self {
        self.cicp = cicp;
        self
    }

    /// Attach optional `HEADER_PARAMETRIC_CICP = 31` color extension (bits 0..=3 only).
    #[must_use]
    pub const fn with_parametric_cicp(mut self, parametric: ParametricCicp) -> Self {
        self.parametric_cicp = Some(parametric);
        self
    }

    /// Set alpha interpretation (valid only when an `Alpha` plane is present).
    #[must_use]
    pub const fn with_alpha_mode(mut self, mode: AlphaMode) -> Self {
        self.alpha_mode = mode;
        self
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    #[must_use]
    pub const fn crop_origin(&self) -> (u32, u32) {
        self.crop_origin
    }

    #[must_use]
    pub const fn chroma_siting(&self) -> ChromaSiting {
        self.chroma_siting
    }

    #[must_use]
    pub fn planes(&self) -> &[PlaneSpec] {
        &self.planes
    }

    #[must_use]
    pub fn plane_count(&self) -> usize {
        self.planes.len()
    }

    #[must_use]
    pub const fn has_per_plane_coding(&self) -> bool {
        self.per_plane_coding
    }

    #[must_use]
    pub const fn cicp(&self) -> Cicp {
        self.cicp
    }

    #[must_use]
    pub const fn parametric_cicp(&self) -> Option<&ParametricCicp> {
        self.parametric_cicp.as_ref()
    }

    #[must_use]
    pub const fn alpha_mode(&self) -> AlphaMode {
        self.alpha_mode
    }

    #[must_use]
    pub fn has_alpha(&self) -> bool {
        self.planes.iter().any(|p| p.role == PlanarRole::Alpha)
    }

    /// True if two planar declarations have identical canvas geometry and plane
    /// layouts (ignoring per-plane coding/lossy-color metadata).
    pub(crate) fn same_buffer_layout(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.crop_origin == other.crop_origin
            && self.chroma_siting == other.chroma_siting
            && self.planes.len() == other.planes.len()
            && self
                .planes
                .iter()
                .zip(&other.planes)
                .all(|(a, b)| a.same_layout(*b))
    }

    #[must_use]
    pub fn has_specified_cicp(&self) -> bool {
        self.cicp != Cicp::UNSPECIFIED || self.parametric_cicp.is_some()
    }

    #[cfg(feature = "encode")]
    pub(crate) fn default_cicp(&self) -> Cicp {
        default_cicp_for_planes(&self.planes)
    }

    /// Exact `zenpixels::PlaneFormat::cropped_plane_dimensions` for plane `index`.
    pub fn plane_dimensions(&self, index: usize) -> Result<(u32, u32), Error> {
        let p = self
            .planes
            .get(index)
            .ok_or(Error::InvalidInput("plane index out of range"))?;
        cropped_plane_dims(self.width, self.height, self.crop_origin, p.hx, p.vy)
    }

    /// Tight row byte length for plane `index`.
    pub fn plane_row_bytes(&self, index: usize) -> Result<usize, Error> {
        let p = self
            .planes
            .get(index)
            .ok_or(Error::InvalidInput("plane index out of range"))?;
        let (pw, _) = self.plane_dimensions(index)?;
        let bytes = u64::from(pw)
            .checked_mul(p.sample.bytes() as u64)
            .ok_or(Error::TooLarge)?;
        usize::try_from(bytes).map_err(|_| Error::TooLarge)
    }

    /// Tight buffer byte length for plane `index`.
    pub fn plane_buffer_len(&self, index: usize) -> Result<usize, Error> {
        let (pw, ph) = self.plane_dimensions(index)?;
        let p = &self.planes[index];
        let bytes = u64::from(pw)
            .checked_mul(u64::from(ph))
            .and_then(|v| v.checked_mul(p.sample.bytes() as u64))
            .ok_or(Error::TooLarge)?;
        usize::try_from(bytes).map_err(|_| Error::TooLarge)
    }

    /// Total tight byte count across all planes in `u64` (checked).
    #[must_use]
    pub fn total_buffer_len_u64(&self) -> Option<u64> {
        let mut total = 0u64;
        for (i, p) in self.planes.iter().enumerate() {
            let (pw, ph) = self.plane_dimensions(i).ok()?;
            let bytes = u64::from(pw)
                .checked_mul(u64::from(ph))?
                .checked_mul(p.sample.bytes() as u64)?;
            total = total.checked_add(bytes)?;
        }
        Some(total)
    }

    /// Effective coding of plane `index` given outer header `coding`.
    #[must_use]
    pub fn effective_plane_coding(&self, index: usize, outer_coding: Coding) -> Coding {
        self.planes
            .get(index)
            .and_then(|p| p.coding)
            .unwrap_or(outer_coding)
    }

    /// Effective `(Coding, Option<LossyColor>)` of plane `index` given outer header coding.
    #[must_use]
    pub fn effective_plane_lossy_color(
        &self,
        index: usize,
        outer_coding: Coding,
        outer_lossy_color: Option<crate::LossyColor>,
    ) -> Option<crate::LossyColor> {
        self.effective_plane_mode(index, outer_coding, outer_lossy_color)
            .1
    }

    pub(crate) fn effective_plane_mode(
        &self,
        index: usize,
        outer_coding: Coding,
        outer_lossy_color: Option<crate::LossyColor>,
    ) -> (Coding, Option<crate::LossyColor>) {
        if !self.per_plane_coding {
            return (outer_coding, outer_lossy_color);
        }
        let Some(p) = self.planes.get(index) else {
            return (outer_coding, outer_lossy_color);
        };
        match p.coding.unwrap_or(outer_coding) {
            Coding::Lossless => (Coding::Lossless, None),
            Coding::Lossy => (Coding::Lossy, p.lossy_color.or(outer_lossy_color)),
        }
    }

    /// Synthetic 1-channel `ImageInfo` for plane `index` per §3.5 rule 4.
    pub(crate) fn sub_plane_info(
        &self,
        index: usize,
        plane_w: u32,
        plane_h: u32,
        plane_coding: Coding,
        plane_lossy_color: Option<crate::LossyColor>,
    ) -> ImageInfo {
        let spec = self.planes[index];
        let channels =
            if plane_coding == Coding::Lossless && matches!(spec.role, PlanarRole::Generic(_)) {
                Channels::Scalar
            } else {
                Channels::Gray
            };
        let mut info = ImageInfo::new(plane_w, plane_h, channels, spec.sample);
        info.significant_bits = [spec.sig_bits, 0, 0, 0];
        info.alpha_mode = AlphaMode::Straight;
        info.cicp = match plane_coding {
            Coding::Lossless => Cicp::UNSPECIFIED,
            Coding::Lossy => Cicp {
                color_primaries: 2,
                transfer_characteristics: if plane_lossy_color == Some(crate::LossyColor::QYbr) {
                    2
                } else if spec.sample.is_float() {
                    8
                } else {
                    self.cicp.transfer_characteristics
                },
                matrix_coefficients: 0,
                full_range: true,
            },
        };
        if plane_coding == Coding::Lossy
            && plane_lossy_color != Some(crate::LossyColor::QYbr)
            && let Some(pc) = self.parametric_cicp
        {
            info = info.with_parametric_cicp(pc);
        }
        info
    }

    /// Resolve per-plane and outer `(Coding, Option<LossyColor>)` for encoding.
    #[cfg(feature = "encode")]
    pub(crate) fn resolve_encoding(
        &self,
        plane_configs: &[crate::ImiEncoderConfig],
    ) -> Result<(Self, Coding, Option<crate::LossyColor>), Error> {
        use crate::LossyColor;
        use crate::config::Lowered;
        if plane_configs.len() != self.planes.len() {
            return Err(Error::InvalidInput("planar plane config count mismatch"));
        }
        let cfg_coding = |cfg: &crate::ImiEncoderConfig| match cfg.lower() {
            Lowered::Lossy(_) => Coding::Lossy,
            _ => Coding::Lossless,
        };
        let default_coding = cfg_coding(&plane_configs[0]);
        let mut resolved_planes: Vec<(Coding, Option<LossyColor>, bool)> =
            Vec::with_capacity(self.planes.len());

        for (i, spec) in self.planes.iter().enumerate() {
            let pc = if self.per_plane_coding {
                spec.coding.unwrap_or_else(|| cfg_coding(&plane_configs[i]))
            } else {
                default_coding
            };
            if pc == Coding::Lossless {
                resolved_planes.push((Coding::Lossless, None, false));
                continue;
            }
            if !spec.sample.lossy_capable() {
                return Err(Error::Unsupported("planar lossy plane sample type"));
            }
            let lossy_cfg = match plane_configs[i].lower() {
                Lowered::Lossy(c) => c,
                _ => {
                    let Lowered::Lossy(c) = crate::ImiEncoderConfig::lossy(85.0).lower() else {
                        unreachable!()
                    };
                    c
                }
            };
            let explicit_color = match (spec.lossy_color, lossy_cfg.color_explicit) {
                (Some(a), true) if a != lossy_cfg.color => {
                    return Err(Error::InvalidInput(
                        "plane lossy color conflicts with encoder config",
                    ));
                }
                (Some(a), _) => Some(a),
                (None, true) => Some(lossy_cfg.color),
                (None, false) => None,
            };
            let (req_color, color_explicit) = match explicit_color {
                Some(c) => (c, true),
                None => (lossy_cfg.color, false),
            };
            let is_light_plane = matches!(
                spec.role,
                PlanarRole::Y | PlanarRole::R | PlanarRole::G | PlanarRole::B
            );
            let mut probe_info = ImageInfo::new(8, 8, Channels::Gray, spec.sample);
            probe_info.significant_bits = [spec.sig_bits, 0, 0, 0];
            probe_info.cicp = Cicp {
                color_primaries: 2,
                transfer_characteristics: if spec.sample.is_float() {
                    8
                } else if is_light_plane || (color_explicit && req_color == LossyColor::Xyb) {
                    self.cicp.transfer_characteristics
                } else {
                    // Non-luminance planes (Cb/Cr/CMYK/Alpha/Generic) default to code-value QYbr
                    // under Auto instead of applying an RGB EOTF.
                    2
                },
                matrix_coefficients: 0,
                full_range: true,
            };
            if let Some(pc_meta) = self.parametric_cicp
                && (is_light_plane || (color_explicit && req_color == LossyColor::Xyb))
            {
                probe_info = probe_info.with_parametric_cicp(pc_meta);
            }
            let kind = match spec.sample {
                SampleType::U8 => crate::lossy::InputKind::U8,
                SampleType::U16 => crate::lossy::InputKind::U16,
                SampleType::U32 => crate::lossy::InputKind::U32,
                SampleType::F16 => crate::lossy::InputKind::F16,
                SampleType::F32 => crate::lossy::InputKind::F32,
                _ => return Err(Error::Unsupported("planar lossy plane sample type")),
            };
            let (color, _, _) = crate::lossy::resolve_encoder_color_and_transfer(
                &probe_info,
                kind,
                req_color,
                color_explicit,
                lossy_cfg.decode_speed,
                lossy_cfg.qybr_params,
            )?;
            resolved_planes.push((Coding::Lossy, Some(color), color_explicit));
        }

        if self.per_plane_coding {
            let mut info = self.clone();
            let mut any_xyb = false;
            let mut any_qybr = false;
            for (p, &(pc, plc, _)) in info.planes.iter_mut().zip(&resolved_planes) {
                p.coding = Some(pc);
                p.lossy_color = plc;
                if plc == Some(LossyColor::Xyb) {
                    any_xyb = true;
                } else if plc == Some(LossyColor::QYbr) {
                    any_qybr = true;
                }
            }
            let (outer_coding, outer_color) = if any_xyb {
                (Coding::Lossy, Some(LossyColor::Xyb))
            } else if any_qybr {
                (Coding::Lossy, Some(LossyColor::QYbr))
            } else {
                (Coding::Lossless, None)
            };
            info.validate(outer_coding, outer_color)
                .map_err(|e| match e {
                    Error::Corrupt(m) => Error::InvalidInput(m),
                    other => other,
                })?;
            return Ok((info, outer_coding, outer_color));
        }

        if default_coding == Coding::Lossless {
            self.validate(Coding::Lossless, None).map_err(|e| match e {
                Error::Corrupt(m) => Error::InvalidInput(m),
                other => other,
            })?;
            return Ok((self.clone(), Coding::Lossless, None));
        }

        let any_xyb = resolved_planes
            .iter()
            .any(|&(_, c, _)| c == Some(LossyColor::Xyb));
        let any_qybr = resolved_planes
            .iter()
            .any(|&(_, c, _)| c == Some(LossyColor::QYbr));
        let outer_color = if any_xyb && any_qybr {
            let any_explicit_xyb = resolved_planes
                .iter()
                .any(|&(_, c, exp)| exp && c == Some(LossyColor::Xyb));
            let any_explicit_qybr = resolved_planes
                .iter()
                .any(|&(_, c, exp)| exp && c == Some(LossyColor::QYbr));
            let all_qybr_ok = self
                .planes
                .iter()
                .all(|p| LossyColor::QYbr.supports_sample(p.sample));
            if all_qybr_ok && !any_explicit_xyb {
                LossyColor::QYbr
            } else if !any_explicit_qybr {
                LossyColor::Xyb
            } else {
                return Err(Error::InvalidInput(
                    "mixed planar lossy colors require per-plane coding",
                ));
            }
        } else if any_qybr {
            LossyColor::QYbr
        } else {
            LossyColor::Xyb
        };
        self.validate(Coding::Lossy, Some(outer_color))
            .map_err(|e| match e {
                Error::Corrupt(m) => Error::InvalidInput(m),
                other => other,
            })?;
        Ok((self.clone(), Coding::Lossy, Some(outer_color)))
    }

    /// Union of sample/model features required by this planar layout.
    pub(crate) fn required_sample_features(&self, outer_coding: Coding) -> Features {
        let mut f = Features::EMPTY.with(Feature::Planar);
        for p in &self.planes {
            if let Some(need) = p.sample.required_feature() {
                f = f.with(need);
            }
            if p.sample.bytes() >= 4 {
                f = f.with(Feature::Samples32);
            }
            if p.coding.unwrap_or(outer_coding) == Coding::Lossy {
                f = f.with(Feature::Lossy);
            }
        }
        if self.parametric_cicp.is_some() {
            f = f.with(Feature::ParametricCicp);
        }
        f
    }

    /// Validate all §3.2–§3.4 invariants.
    pub(crate) fn validate(
        &self,
        outer_coding: Coding,
        outer_lossy_color: Option<crate::LossyColor>,
    ) -> Result<(), Error> {
        if self.width == 0 || self.height == 0 {
            return Err(Error::Corrupt("bad planar dimensions"));
        }
        if self.planes.is_empty() || self.planes.len() > 255 {
            return Err(Error::Corrupt("invalid planar plane_count"));
        }
        match (outer_coding, outer_lossy_color) {
            (Coding::Lossless, None) | (Coding::Lossy, Some(_)) => {}
            _ => return Err(Error::Corrupt("planar outer coding mismatch")),
        }
        let mut has_anchor = false;
        let mut family = 0u8;
        let mut has_cb_cr = false;
        let mut has_y = false;
        let mut has_rgb = false;
        let mut has_cmyk = false;
        let mut has_alpha = false;
        let mut any_xyb = false;
        let mut any_qybr = false;

        for (i, p) in self.planes.iter().enumerate() {
            if p.hx == 0 || p.vy == 0 {
                return Err(Error::Corrupt("zero planar subsampling divisor"));
            }
            if p.hx == 1 && p.vy == 1 {
                has_anchor = true;
            }
            if p.sig_bits != 0 && (p.sample.is_float() || u32::from(p.sig_bits) >= p.sample.depth())
            {
                return Err(Error::Corrupt("invalid planar sig_bits"));
            }
            let _ = cropped_plane_dims(self.width, self.height, self.crop_origin, p.hx, p.vy)?;
            // Unique roles (and unique generic_id among Generic).
            for prev in &self.planes[..i] {
                if prev.role == p.role {
                    return Err(Error::Corrupt("duplicate planar role"));
                }
            }
            let fam = p.role.family();
            if fam != 0 {
                if family != 0 && family != fam {
                    return Err(Error::Corrupt("mixed planar color families"));
                }
                family = fam;
            }
            match p.role {
                PlanarRole::Y => has_y = true,
                PlanarRole::Cb | PlanarRole::Cr => has_cb_cr = true,
                PlanarRole::R | PlanarRole::G | PlanarRole::B => has_rgb = true,
                PlanarRole::Cyan | PlanarRole::Magenta | PlanarRole::Yellow | PlanarRole::Key => {
                    has_cmyk = true
                }
                PlanarRole::Alpha => has_alpha = true,
                PlanarRole::Generic(_) => {}
            }
            let (pcoding, pcolor) = self.effective_plane_mode(i, outer_coding, outer_lossy_color);
            if pcoding == Coding::Lossy {
                let Some(color) = pcolor else {
                    return Err(Error::Corrupt("planar outer coding mismatch"));
                };
                match color {
                    crate::LossyColor::Xyb => any_xyb = true,
                    crate::LossyColor::QYbr => any_qybr = true,
                }
                if !p.sample.lossy_capable() || !color.supports_sample(p.sample) {
                    return Err(Error::Corrupt("planar lossy plane sample type"));
                }
            }
        }
        if !has_anchor {
            return Err(Error::Corrupt("planar image lacks (1, 1) anchor plane"));
        }
        if self.per_plane_coding {
            let (expected_outer, expected_color) = if any_xyb {
                (Coding::Lossy, Some(crate::LossyColor::Xyb))
            } else if any_qybr {
                (Coding::Lossy, Some(crate::LossyColor::QYbr))
            } else {
                (Coding::Lossless, None)
            };
            if outer_coding != expected_outer || outer_lossy_color != expected_color {
                return Err(Error::Corrupt("planar outer coding mismatch"));
            }
        }
        if self.total_buffer_len_u64().is_none() {
            return Err(Error::TooLarge);
        }
        // Alpha mode requires Alpha plane.
        if !has_alpha && self.alpha_mode != AlphaMode::Straight {
            return Err(Error::Corrupt("planar alpha_mode without Alpha plane"));
        }
        // CICP & parametric CICP invariants (§3.4 rule 5).
        if has_cb_cr {
            if self.cicp.matrix_coefficients == 0 {
                return Err(Error::Corrupt("planar YCbCr requires CICP MC != 0"));
            }
            if let Some(pc) = &self.parametric_cicp {
                pc.validate_color_fields(self.cicp, false)?;
            }
        } else if has_rgb || has_y {
            if self.cicp.matrix_coefficients != 0 {
                return Err(Error::Corrupt("planar RGB or mono Y requires CICP MC == 0"));
            }
            if let Some(pc) = &self.parametric_cicp {
                pc.validate_color_fields(self.cicp, has_y && !has_rgb)?;
            }
        } else {
            // CMYK or Generic-only (optional Alpha).
            let _ = has_cmyk;
            if self.cicp != Cicp::UNSPECIFIED || self.parametric_cicp.is_some() {
                return Err(Error::Corrupt(
                    "planar CMYK/Generic-only requires Cicp::UNSPECIFIED and no parametric CICP",
                ));
            }
        }
        Ok(())
    }

    /// Encode `HEADER_PLANAR = 33` record payload.
    #[cfg(feature = "encode")]
    pub(crate) fn encode_header_record(
        &self,
        outer_coding: Coding,
        outer_lossy_color: Option<crate::LossyColor>,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        self.validate(outer_coding, outer_lossy_color)
            .map_err(|e| match e {
                Error::Corrupt(m) => Error::InvalidInput(m),
                other => other,
            })?;
        let mut flags = 0u64;
        if self.crop_origin != (0, 0) {
            flags |= FLAG_CROP_ORIGIN;
        }
        if self.chroma_siting != ChromaSiting::Unknown {
            flags |= FLAG_CHROMA_SITING;
        }
        if self.per_plane_coding {
            flags |= FLAG_PER_PLANE_CODING;
        }
        put_varint(out, flags);
        out.push(self.planes.len() as u8);
        if flags & FLAG_CROP_ORIGIN != 0 {
            put_varint(out, u64::from(self.crop_origin.0));
            put_varint(out, u64::from(self.crop_origin.1));
        }
        if flags & FLAG_CHROMA_SITING != 0 {
            out.push(self.chroma_siting as u8);
        }
        for (i, p) in self.planes.iter().enumerate() {
            out.push(p.role.wire_kind());
            if let PlanarRole::Generic(id) = p.role {
                put_varint(out, u64::from(id));
            }
            out.push(p.sample as u8);
            out.push(p.sig_bits);
            out.push(p.hx);
            out.push(p.vy);
            if self.per_plane_coding {
                let (pc, plc) = self.effective_plane_mode(i, outer_coding, outer_lossy_color);
                let byte = match (pc, plc) {
                    (Coding::Lossless, _) => 0u8,
                    (Coding::Lossy, Some(crate::LossyColor::QYbr)) => 2u8,
                    (Coding::Lossy, _) => 1u8,
                };
                out.push(byte);
            }
        }
        Ok(())
    }

    /// Parse `HEADER_PLANAR = 33` record payload and validate all header invariants.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn parse_header_record(
        bytes: &[u8],
        width: u32,
        height: u32,
        outer_coding: Coding,
        outer_lossy_color: Option<crate::LossyColor>,
        has_f_alpha: bool,
        alpha_mode: AlphaMode,
        has_f_cicp: bool,
        raw_cicp: Cicp,
        parametric_cicp: Option<ParametricCicp>,
        declared: Features,
    ) -> Result<Self, Error> {
        let mut r = ByteReader::new(bytes);
        let flags = r.varint()?;
        if flags & !FLAGS_KNOWN != 0 {
            return Err(Error::Unsupported("unknown planar header flags"));
        }
        let plane_count = r.u8()? as usize;
        if plane_count == 0 {
            return Err(Error::Corrupt("zero planar plane_count"));
        }
        let crop_origin = if flags & FLAG_CROP_ORIGIN != 0 {
            let ox = r.varint()?;
            let oy = r.varint()?;
            if ox > u64::from(u32::MAX) || oy > u64::from(u32::MAX) {
                return Err(Error::Corrupt("planar crop_origin overflow"));
            }
            if ox == 0 && oy == 0 {
                return Err(Error::Corrupt("non-canonical zero planar crop_origin"));
            }
            (ox as u32, oy as u32)
        } else {
            (0, 0)
        };
        let chroma_siting = if flags & FLAG_CHROMA_SITING != 0 {
            ChromaSiting::from_present_wire(r.u8()?)?
        } else {
            ChromaSiting::Unknown
        };
        let per_plane_coding = flags & FLAG_PER_PLANE_CODING != 0;
        let mut planes = Vec::new();
        planes
            .try_reserve_exact(plane_count)
            .map_err(|_| Error::TooLarge)?;
        for _ in 0..plane_count {
            let role_kind = r.u8()?;
            let role = match role_kind {
                0 => PlanarRole::Y,
                1 => PlanarRole::Cb,
                2 => PlanarRole::Cr,
                3 => PlanarRole::R,
                4 => PlanarRole::G,
                5 => PlanarRole::B,
                6 => PlanarRole::Cyan,
                7 => PlanarRole::Magenta,
                8 => PlanarRole::Yellow,
                9 => PlanarRole::Key,
                10 => PlanarRole::Alpha,
                11 => {
                    let id = r.varint()?;
                    if id > u64::from(u16::MAX) {
                        return Err(Error::Corrupt("planar generic_id overflow"));
                    }
                    PlanarRole::Generic(id as u16)
                }
                _ => return Err(Error::Unsupported("unknown planar role")),
            };
            let sample =
                SampleType::from_u8(r.u8()?).ok_or(Error::Unsupported("unknown sample type"))?;
            let sig_bits = r.u8()?;
            let hx = r.u8()?;
            let vy = r.u8()?;
            let (coding, lossy_color) = if per_plane_coding {
                match r.u8()? {
                    0 => (Some(Coding::Lossless), None),
                    1 => (Some(Coding::Lossy), Some(crate::LossyColor::Xyb)),
                    2 => (Some(Coding::Lossy), Some(crate::LossyColor::QYbr)),
                    _ => return Err(Error::Unsupported("unknown planar plane coding")),
                }
            } else {
                (None, None)
            };
            planes.push(PlaneSpec {
                role,
                sample,
                sig_bits,
                hx,
                vy,
                coding,
                lossy_color,
            });
        }
        if r.remaining() != 0 {
            return Err(Error::Corrupt("planar header trailing bytes"));
        }
        let cicp = if has_f_cicp {
            raw_cicp
        } else {
            default_cicp_for_planes(&planes)
        };
        let info = Self {
            width,
            height,
            crop_origin,
            chroma_siting,
            planes,
            per_plane_coding,
            cicp,
            parametric_cicp,
            alpha_mode,
        };
        if has_f_alpha && !info.has_alpha() {
            return Err(Error::Corrupt("planar F_ALPHA without Alpha plane"));
        }
        info.validate(outer_coding, outer_lossy_color)?;
        // Outer declared features MUST cover every plane's required sample/coding features.
        let need = info.required_sample_features(outer_coding);
        if !declared.covers(need) {
            return Err(Error::Corrupt("planar plane requires undeclared feature"));
        }
        Ok(info)
    }
}

fn default_cicp_for_planes(planes: &[PlaneSpec]) -> Cicp {
    let has_cmyk = planes.iter().any(|p| p.role.family() == 3);
    let has_color = planes.iter().any(|p| matches!(p.role.family(), 1 | 2));
    if has_cmyk || !has_color {
        Cicp::UNSPECIFIED
    } else {
        Cicp::SRGB
    }
}

pub(crate) fn cropped_plane_dims(
    width: u32,
    height: u32,
    crop_origin: (u32, u32),
    hx: u8,
    vy: u8,
) -> Result<(u32, u32), Error> {
    if width == 0 || height == 0 || hx == 0 || vy == 0 {
        return Err(Error::Corrupt("zero planar dimension or subsampling"));
    }
    let ox = u64::from(crop_origin.0);
    let oy = u64::from(crop_origin.1);
    let w = u64::from(width);
    let h = u64::from(height);
    let hx = u64::from(hx);
    let vy = u64::from(vy);

    let x0 = ox / hx;
    let x1 = ox.checked_add(w).ok_or(Error::TooLarge)?.div_ceil(hx);
    let pw = x1.checked_sub(x0).ok_or(Error::Corrupt("planar width"))?;
    let y0 = oy / vy;
    let y1 = oy.checked_add(h).ok_or(Error::TooLarge)?.div_ceil(vy);
    let ph = y1.checked_sub(y0).ok_or(Error::Corrupt("planar height"))?;
    if pw == 0 || ph == 0 || pw > u64::from(u32::MAX) || ph > u64::from(u32::MAX) {
        return Err(Error::TooLarge);
    }
    Ok((pw as u32, ph as u32))
}

/// Per-plane coding mode in dependent planar `DATA` (`data_flags == 0x01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PlaneMode {
    /// Decode independently (`inter = false`).
    Intra = 0,
    /// Decode against reference plane slice (`inter = true`).
    Inter = 1,
    /// Identical to reference in rect (`plane_lens[k] == 0`, 0 payload bytes).
    Skip = 2,
}

/// Borrowed strided plane pixel view for encoding or digesting.
#[derive(Clone, Copy, Debug)]
pub struct PlaneSlice<'a> {
    data: &'a [u8],
    stride: usize,
}

impl<'a> PlaneSlice<'a> {
    /// Create a strided view over plane bytes.
    #[must_use]
    pub const fn new(data: &'a [u8], stride: usize) -> Self {
        Self { data, stride }
    }

    /// Create a tightly packed view with `stride == row_bytes`.
    #[must_use]
    pub const fn packed(data: &'a [u8], row_bytes: usize) -> Self {
        Self {
            data,
            stride: row_bytes,
        }
    }

    #[must_use]
    pub const fn data(&self) -> &'a [u8] {
        self.data
    }

    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }
}

/// Decoded owned buffer for a single plane.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlaneBuffer {
    data: Vec<u8>,
    width: u32,
    height: u32,
    stride: usize,
    spec: PlaneSpec,
}

impl PlaneBuffer {
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    #[must_use]
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    #[must_use]
    pub const fn spec(&self) -> PlaneSpec {
        self.spec
    }

    #[must_use]
    pub fn as_slice(&self) -> PlaneSlice<'_> {
        PlaneSlice::new(&self.data, self.stride)
    }
}

/// Decoded multi-plane image returned by [`decode_planar`] and [`PlanarFrameDecoder`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlanarImage {
    info: PlanarInfo,
    planes: Vec<PlaneBuffer>,
}

impl PlanarImage {
    /// Construct a zeroed canvas buffer for a validated [`PlanarInfo`].
    pub fn zeroed(info: PlanarInfo) -> Result<Self, Error> {
        let mut planes = Vec::new();
        planes
            .try_reserve_exact(info.plane_count())
            .map_err(|_| Error::TooLarge)?;
        for i in 0..info.plane_count() {
            let (pw, ph) = info.plane_dimensions(i)?;
            let stride = info.plane_row_bytes(i)?;
            let len = info.plane_buffer_len(i)?;
            let mut data = Vec::new();
            data.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
            data.resize(len, 0);
            planes.push(PlaneBuffer {
                data,
                width: pw,
                height: ph,
                stride,
                spec: info.planes[i],
            });
        }
        Ok(Self { info, planes })
    }

    #[must_use]
    pub fn info(&self) -> &PlanarInfo {
        &self.info
    }

    #[must_use]
    pub fn planes(&self) -> &[PlaneBuffer] {
        &self.planes
    }

    #[must_use]
    pub fn planes_mut(&mut self) -> &mut [PlaneBuffer] {
        &mut self.planes
    }

    #[must_use]
    pub fn plane(&self, index: usize) -> Option<&PlaneBuffer> {
        self.planes.get(index)
    }

    /// Borrow all planes as [`PlaneSlice`]s.
    #[must_use]
    pub fn plane_slices(&self) -> Vec<PlaneSlice<'_>> {
        self.planes.iter().map(PlaneBuffer::as_slice).collect()
    }

    pub(crate) fn try_clone(&self) -> Result<Self, Error> {
        let mut dst = Self::zeroed(self.info.clone())?;
        for (d, s) in dst.planes.iter_mut().zip(&self.planes) {
            d.data.copy_from_slice(&s.data);
        }
        Ok(dst)
    }
}

/// Parsed Option A planar `DATA` framing.
pub(crate) struct ParsedPlanarData<'a> {
    pub(crate) modes: Vec<PlaneMode>,
    pub(crate) payloads: Vec<&'a [u8]>,
}

/// Standalone `O(N)` extent parser for open-length (`len == None`) planar `DATA` chunks (§3.5 rule 3).
pub(crate) fn open_planar_data_len(data: &[u8], plane_count: usize) -> Result<usize, Error> {
    let mut r = ByteReader::new(data);
    let data_flags = r.u8()?;
    match data_flags {
        0 => {}
        1 => {
            let mode_bytes = plane_count.div_ceil(4);
            r.bytes(mode_bytes)?;
        }
        _ => return Err(Error::Unsupported("unknown planar DATA flags")),
    }
    let mut sum = 0u64;
    for _ in 0..plane_count {
        let len = r.varint()?;
        sum = sum.checked_add(len).ok_or(Error::TooLarge)?;
    }
    let total = (r.pos as u64).checked_add(sum).ok_or(Error::TooLarge)?;
    if total > data.len() as u64 {
        return Err(Error::Corrupt("planar DATA extent"));
    }
    usize::try_from(total).map_err(|_| Error::TooLarge)
}

/// Parse Option A planar `DATA` payload with strict self-describing mode validation (§3.5).
pub(crate) fn parse_planar_data<'a>(
    data: &'a [u8],
    plane_count: usize,
    inter: bool,
) -> Result<ParsedPlanarData<'a>, Error> {
    let mut r = ByteReader::new(data);
    let data_flags = r.u8()?;
    let modes = match data_flags {
        0 => vec![PlaneMode::Intra; plane_count],
        1 => {
            if !inter {
                return Err(Error::Corrupt("planar inter modes on intra frame"));
            }
            let mode_bytes_len = plane_count.div_ceil(4);
            let mode_bytes = r.bytes(mode_bytes_len)?;
            let mut modes = Vec::new();
            modes
                .try_reserve_exact(plane_count)
                .map_err(|_| Error::TooLarge)?;
            for k in 0..plane_count {
                let bits = (mode_bytes[k / 4] >> ((k % 4) * 2)) & 0x03;
                let mode = match bits {
                    0 => PlaneMode::Intra,
                    1 => PlaneMode::Inter,
                    2 => PlaneMode::Skip,
                    _ => return Err(Error::Unsupported("unknown planar plane mode")),
                };
                modes.push(mode);
            }
            let rem = plane_count % 4;
            if rem != 0 {
                let used_mask = (1u8 << (rem * 2)) - 1;
                if mode_bytes[mode_bytes_len - 1] & !used_mask != 0 {
                    return Err(Error::Corrupt("nonzero unused planar mode bits"));
                }
            }
            modes
        }
        _ => return Err(Error::Unsupported("unknown planar DATA flags")),
    };

    let mut lens = Vec::new();
    lens.try_reserve_exact(plane_count)
        .map_err(|_| Error::TooLarge)?;
    let mut sum = 0u64;
    for &mode in &modes {
        let len = r.varint()?;
        if mode == PlaneMode::Skip && len != 0 {
            return Err(Error::Corrupt("skipped plane has nonzero length"));
        }
        if mode != PlaneMode::Skip && len == 0 {
            return Err(Error::Corrupt("non-skipped plane has zero length"));
        }
        sum = sum.checked_add(len).ok_or(Error::TooLarge)?;
        lens.push(len);
    }
    let total = (r.pos as u64).checked_add(sum).ok_or(Error::TooLarge)?;
    if total != data.len() as u64 {
        return Err(Error::Corrupt("planar DATA extent"));
    }
    let mut payloads = Vec::new();
    payloads
        .try_reserve_exact(plane_count)
        .map_err(|_| Error::TooLarge)?;
    for len in lens {
        let n = usize::try_from(len).map_err(|_| Error::TooLarge)?;
        payloads.push(r.bytes(n)?);
    }
    Ok(ParsedPlanarData { modes, payloads })
}

#[cfg(feature = "encode")]
pub(crate) fn encode_planar_data(
    data_flags: u8,
    modes: &[PlaneMode],
    payloads: &[&[u8]],
) -> Result<Vec<u8>, Error> {
    let n = payloads.len();
    let payload_total: usize = payloads
        .iter()
        .try_fold(0usize, |acc, p| acc.checked_add(p.len()))
        .ok_or(Error::TooLarge)?;
    let mut out = Vec::new();
    out.try_reserve(1 + n.div_ceil(4) + n * 4 + payload_total)
        .map_err(|_| Error::TooLarge)?;
    out.push(data_flags);
    if data_flags == 1 {
        let mode_len = n.div_ceil(4);
        let start = out.len();
        out.resize(start + mode_len, 0);
        for (k, &mode) in modes.iter().enumerate() {
            out[start + k / 4] |= (mode as u8) << ((k % 4) * 2);
        }
    }
    for p in payloads {
        put_varint(&mut out, p.len() as u64);
    }
    for p in payloads {
        out.extend_from_slice(p);
    }
    Ok(out)
}

/// Reject `DirectoryPlacement::Tail` inside any planar sub-plane payload (§3.5 rule 5).
pub(crate) fn check_subplane_directory_placement(
    payload: &[u8],
) -> Result<DirectoryPlacement, Error> {
    let mut r = ByteReader::new(payload);
    let setup_len = r.var_usize()?;
    r.bytes(setup_len)?;
    let placement = DirectoryPlacement::try_from(r.varint()?)?;
    if placement == DirectoryPlacement::Tail {
        return Err(Error::Corrupt(
            "tail directory forbidden inside planar sub-plane",
        ));
    }
    Ok(placement)
}

/// Encode a single 1-channel V4 sub-plane payload, returning `(data_payload, features)`.
#[cfg(feature = "encode")]
pub(crate) fn encode_subplane(
    sub_info: &ImageInfo,
    plane_coding: Coding,
    plane_lossy_color: Option<crate::LossyColor>,
    src: PlaneSlice<'_>,
    reference: Option<PlaneSlice<'_>>,
    cfg: &crate::ImiEncoderConfig,
    directory: DirectoryPlacement,
) -> Result<(Vec<u8>, Features), Error> {
    use crate::config::Lowered;
    if directory == DirectoryPlacement::Tail {
        return Err(Error::InvalidInput(
            "planar sub-planes support DirectoryPlacement::None or Front only",
        ));
    }
    let required = sub_info
        .checked_stride_len(src.stride)
        .ok_or(Error::InvalidInput("planar source stride/extent"))?;
    if src.data.len() < required {
        return Err(Error::InvalidInput("planar source buffer too small"));
    }
    let none_meta = Metadata::default();
    let lowered = cfg.lower();
    let encoded_file = match plane_coding {
        Coding::Lossless => {
            if directory == DirectoryPlacement::Front && reference.is_none() {
                let max_obj = required.saturating_mul(2).max(1 << 20);
                let min_working = max_obj.saturating_add(16 << 20);
                let mut front_cfg = cfg.clone();
                if let Some(mut rg) = front_cfg.row_groups() {
                    if rg.max_working_bytes < min_working {
                        rg.max_working_bytes = min_working;
                        front_cfg = front_cfg.with_row_groups(Some(rg));
                    }
                } else {
                    front_cfg = front_cfg.with_row_groups(Some(crate::RowGroups::new(
                        sub_info.width.max(1),
                        sub_info.height.clamp(1, 64),
                        min_working,
                    )));
                }
                let spatial = crate::v4::SpatialConfig {
                    tile_columns: 1,
                    tile_rows: 1,
                    order: crate::v4::TileOrder::Raster,
                    integrity: crate::v4::ObjectIntegrity::None,
                    limits: crate::v4::TileLimits {
                        max_object_bytes: max_obj as u64,
                        max_tile_bytes: max_obj as u64,
                    },
                };
                let tile_file = crate::v4::encode_numeric(
                    sub_info.clone(),
                    src.data,
                    src.stride,
                    &none_meta,
                    &front_cfg,
                    spatial,
                )?;
                let session =
                    DecodeSession::new(DecodePolicy::default().with_output_limits(Limits::NONE));
                let parsed = crate::v4::file::parse_file(&tile_file, &session)?;
                let (tail, chunk_len) = parsed
                    .trailing_index
                    .ok_or(Error::Corrupt("missing V4 tail directory"))?;
                let index = crate::v4::file::check_tail_locator(tail, chunk_len)?;
                let front = crate::v4::reframe::front_payload(parsed.data, index, usize::MAX)?;
                return Ok((front, parsed.declared));
            }
            match &lowered {
                Lowered::Lossless(c) => {
                    if let Some(refr) = reference {
                        crate::v1::encode_v4_inter_frame(
                            src.data,
                            src.stride,
                            sub_info,
                            &none_meta,
                            c,
                            (refr.data, refr.stride),
                            true,
                            crate::v4::inter_delta::InterProbeMode::ExplicitReference,
                            &how_far::NoPulse,
                        )?
                    } else {
                        crate::v1::encode_v4_frame(
                            src.data, src.stride, sub_info, &none_meta, c, None,
                        )?
                    }
                }
                Lowered::Lossy(_) => {
                    let c = crate::ImiEncoderConfig::lossless().lower();
                    let Lowered::Lossless(c) = &c else {
                        unreachable!()
                    };
                    if let Some(refr) = reference {
                        crate::v1::encode_v4_inter_frame(
                            src.data,
                            src.stride,
                            sub_info,
                            &none_meta,
                            c,
                            (refr.data, refr.stride),
                            true,
                            crate::v4::inter_delta::InterProbeMode::ExplicitReference,
                            &how_far::NoPulse,
                        )?
                    } else {
                        crate::v1::encode_v4_frame(
                            src.data, src.stride, sub_info, &none_meta, c, None,
                        )?
                    }
                }
            }
        }
        Coding::Lossy => {
            let color = plane_lossy_color.ok_or(Error::InvalidInput(
                "planar lossy sub-plane needs lossy color",
            ))?;
            let lossy_cfg = match &lowered {
                Lowered::Lossy(c) => c.clone(),
                _ => {
                    let Lowered::Lossy(c) = crate::ImiEncoderConfig::lossy(85.0).lower() else {
                        unreachable!()
                    };
                    c
                }
            };
            let mut lossy_cfg = lossy_cfg;
            lossy_cfg.color = color;
            lossy_cfg.color_explicit = true;
            // 1-ch QYbr is exact linear identity independent of (g1,g2,k0,k2,alpha);
            // keep default SRGB params to omit 20 wire bytes per sub-plane.
            lossy_cfg.qybr_params = None;
            crate::lossy::encode_lossy_v4_frame(
                src.data,
                src.stride,
                sub_info,
                &none_meta,
                &lossy_cfg,
                reference.map(|r| (r.data, r.stride)),
            )?
        }
    };
    let session = DecodeSession::new(DecodePolicy::default().with_output_limits(Limits::NONE));
    let parsed = crate::v4::file::parse_file(&encoded_file, &session)?;
    if plane_coding == Coding::Lossy && parsed.header.lossy_color != plane_lossy_color {
        return Err(Error::Unsupported("planar lossy sub-plane color mismatch"));
    }
    let mut payload = parsed.data.to_vec();
    if directory == DirectoryPlacement::Front {
        let placement = check_subplane_directory_placement(&payload);
        if placement.is_err()
            && let Some((tail, chunk_len)) = parsed.trailing_index
        {
            let index = crate::v4::file::check_tail_locator(tail, chunk_len)?;
            payload = crate::v4::reframe::front_payload(parsed.data, index, usize::MAX)?;
        }
    }
    check_subplane_directory_placement(&payload)?;
    Ok((payload, parsed.declared))
}

/// Decode one non-skipped V4 sub-plane payload into `dst` (with optional `inter` reference in `dst`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_subplane_into<C: Fn() -> bool + Sync>(
    sub_info: ImageInfo,
    plane_coding: Coding,
    plane_lossy_color: Option<crate::LossyColor>,
    outer_declared: Features,
    payload: &[u8],
    dst: &mut [u8],
    dst_stride: usize,
    inter: bool,
    session: &DecodeSession<C>,
) -> Result<(), Error> {
    check_subplane_directory_placement(payload)?;
    let synthetic_header = Header {
        version: crate::parse::header::HEADER_VERSION,
        info: sub_info,
        coding: plane_coding,
        lossy_color: plane_lossy_color,
        decode_speed: crate::DecodeSpeed::Balanced,
        orientation: 1,
        features: outer_declared,
        float_guarantees: crate::float_guarantees::EMPTY,
        planar_float_guarantees: Vec::new(),
        resource_hint: None,
        planar: None,
    };
    let synthetic_file = crate::container::File {
        encoded_len: payload.len(),
        header: synthetic_header,
        metadata: Vec::new(),
        data: payload,
        data_open: false,
        previews: Vec::new(),
        anim: None,
        frames: Vec::new(),
        declared: outer_declared,
        checksum: None,
        pixelsum: crate::pixelsum::Table::Absent,
        trailing_index: None,
        metadata_limits: None,
    };
    let image =
        crate::v4::decode::ImageFile::from_parsed(synthetic_file, payload.len(), session, None)?;
    crate::v4::decode::run_file_mode(image, dst, dst_stride, session, None, 1, inter).map(|_| ())
}

/// Encode a still planar V4 image using a single encoder configuration for all planes.
#[cfg(feature = "encode")]
pub fn encode_planar(
    info: &PlanarInfo,
    planes: &[PlaneSlice<'_>],
    meta: &Metadata,
    cfg: &crate::ImiEncoderConfig,
) -> Result<Vec<u8>, crate::At<Error>> {
    encode_planar_raw(info, planes, meta, cfg).map_err(|error| error.traced())
}

#[cfg(feature = "encode")]
pub(crate) fn encode_planar_raw(
    info: &PlanarInfo,
    planes: &[PlaneSlice<'_>],
    meta: &Metadata,
    cfg: &crate::ImiEncoderConfig,
) -> Result<Vec<u8>, Error> {
    let configs = vec![cfg.clone(); info.plane_count()];
    encode_planar_with_configs_raw(
        info,
        planes,
        meta,
        &configs,
        DirectoryPlacement::None,
        false,
    )
}

/// Encode a still planar V4 image with per-plane encoder configurations, directory placement
/// (`None` or `Front`), and bounded or open-length `DATA` framing.
#[cfg(feature = "encode")]
pub fn encode_planar_with_configs(
    info: &PlanarInfo,
    planes: &[PlaneSlice<'_>],
    meta: &Metadata,
    plane_configs: &[crate::ImiEncoderConfig],
    directory: DirectoryPlacement,
    open_data: bool,
) -> Result<Vec<u8>, crate::At<Error>> {
    encode_planar_with_configs_raw(info, planes, meta, plane_configs, directory, open_data)
        .map_err(|error| error.traced())
}

#[cfg(feature = "encode")]
pub(crate) fn encode_planar_with_configs_raw(
    info: &PlanarInfo,
    planes: &[PlaneSlice<'_>],
    meta: &Metadata,
    plane_configs: &[crate::ImiEncoderConfig],
    directory: DirectoryPlacement,
    open_data: bool,
) -> Result<Vec<u8>, Error> {
    if planes.len() != info.plane_count() || plane_configs.len() != info.plane_count() {
        return Err(Error::InvalidInput("planar plane or config count mismatch"));
    }
    let (resolved_info, outer_coding, outer_lossy_color) = info.resolve_encoding(plane_configs)?;
    let mut features = resolved_info.required_sample_features(outer_coding);
    let mut sub_payloads: Vec<Vec<u8>> = Vec::with_capacity(resolved_info.plane_count());
    for i in 0..resolved_info.plane_count() {
        let (pw, ph) = resolved_info.plane_dimensions(i)?;
        let (pc, plc) = resolved_info.effective_plane_mode(i, outer_coding, outer_lossy_color);
        let sub_info = resolved_info.sub_plane_info(i, pw, ph, pc, plc);
        let (bytes, sub_feats) = encode_subplane(
            &sub_info,
            pc,
            plc,
            planes[i],
            None,
            &plane_configs[i],
            directory,
        )?;
        features = features.union(sub_feats);
        sub_payloads.push(bytes);
    }
    let refs: Vec<&[u8]> = sub_payloads.iter().map(Vec::as_slice).collect();
    let data = encode_planar_data(0, &[], &refs)?;
    let mut out = Vec::new();
    crate::container::write_planar_head(
        &mut out,
        &resolved_info,
        meta,
        outer_coding,
        outer_lossy_color,
        plane_configs[0].decode_speed().unwrap_or_default(),
        features,
    )?;
    if open_data {
        out.extend_from_slice(b"DATA");
        put_varint(&mut out, 0); // open chunk length
        out.extend_from_slice(&data);
    } else {
        crate::container::put_data(&mut out, &data);
    }
    crate::checksum::finish_file_with_provider(
        out,
        plane_configs[0]
            .checksum()
            .then_some(plane_configs[0].hash_algorithm()),
        plane_configs[0].hash_provider(),
    )
}

/// Decode a planar V4 image with [`Limits::DEFAULT`].
pub fn decode_planar(data: &[u8]) -> Result<PlanarImage, crate::At<Error>> {
    decode_planar_raw(data).map_err(|error| error.traced())
}

pub(crate) fn decode_planar_raw(data: &[u8]) -> Result<PlanarImage, Error> {
    decode_planar_with_limits_raw(data, &Limits::DEFAULT)
}

/// Decode a planar V4 image under explicit [`Limits`].
pub fn decode_planar_with_limits(
    data: &[u8],
    limits: &Limits,
) -> Result<PlanarImage, crate::At<Error>> {
    decode_planar_with_limits_raw(data, limits).map_err(|error| error.traced())
}

pub(crate) fn decode_planar_with_limits_raw(
    data: &[u8],
    limits: &Limits,
) -> Result<PlanarImage, Error> {
    let mut session = DecodeSession::new(DecodePolicy::default().with_output_limits(*limits));
    decode_planar_with_session_raw(data, &mut session)
}

/// Decode a planar V4 image under a caller-owned [`DecodeSession`] (enforcing memory,
/// work, metadata, resource-hint, and cancellation budgets BEFORE allocating output planes).
pub fn decode_planar_with_session<C: Fn() -> bool + Sync>(
    data: &[u8],
    session: &mut DecodeSession<C>,
) -> Result<PlanarImage, crate::At<Error>> {
    decode_planar_with_session_raw(data, session).map_err(|error| error.traced())
}

pub(crate) fn decode_planar_with_session_raw<C: Fn() -> bool + Sync>(
    data: &[u8],
    session: &mut DecodeSession<C>,
) -> Result<PlanarImage, Error> {
    session.admit_input(data)?;
    let _input = session.v4_precharged()?;
    let file = crate::v4::file::parse_file(data, session)?;
    let planar = file
        .header
        .planar
        .as_ref()
        .ok_or(Error::InvalidInput("file is not a planar image"))?
        .clone();
    // Enforce total planar output bytes against output Limits and work budget BEFORE allocating!
    check_planar_limits(&planar, &session.output_limits())?;
    let total_bytes = planar.total_buffer_len_u64().ok_or(Error::TooLarge)?;
    session.adapter_work(u128::from(total_bytes))?;
    let parsed = parse_planar_data(file.data, planar.plane_count(), false)?;
    let mut image = PlanarImage::zeroed(planar.clone())?;
    for i in 0..planar.plane_count() {
        let (pw, ph) = planar.plane_dimensions(i)?;
        let (pc, plc) = planar.effective_plane_mode(i, file.header.coding, file.header.lossy_color);
        let sub_info = planar.sub_plane_info(i, pw, ph, pc, plc);
        let dst_stride = image.planes[i].stride;
        decode_subplane_into(
            sub_info,
            pc,
            plc,
            file.declared,
            parsed.payloads[i],
            &mut image.planes[i].data,
            dst_stride,
            false,
            session,
        )?;
    }
    if matches!(file.pixelsum, crate::pixelsum::Table::Known(..)) {
        let slices = image.plane_slices();
        file.pixelsum.verify_planar_checked_with_provider(
            0,
            &planar,
            &slices,
            1,
            session.hash_provider(),
            || session.adapter_work(64 * 1024),
        )?;
    }
    Ok(image)
}

/// Decode a planar V4 image across up to `threads` parallel threads (independent per-plane decode).
#[cfg(feature = "std")]
pub fn decode_planar_threads(
    data: &[u8],
    threads: usize,
    limits: &Limits,
) -> Result<PlanarImage, crate::At<Error>> {
    decode_planar_threads_raw(data, threads, limits).map_err(|error| error.traced())
}

#[cfg(feature = "std")]
pub(crate) fn decode_planar_threads_raw(
    data: &[u8],
    threads: usize,
    limits: &Limits,
) -> Result<PlanarImage, Error> {
    if threads <= 1 {
        return decode_planar_with_limits_raw(data, limits);
    }
    let session = DecodeSession::new(DecodePolicy::default().with_output_limits(*limits));
    session.admit_input(data)?;
    let _input = session.v4_precharged()?;
    let file = crate::v4::file::parse_file(data, &session)?;
    let planar = file
        .header
        .planar
        .as_ref()
        .ok_or(Error::InvalidInput("file is not a planar image"))?
        .clone();
    check_planar_limits(&planar, limits)?;
    let parsed = parse_planar_data(file.data, planar.plane_count(), false)?;
    let mut image = PlanarImage::zeroed(planar.clone())?;
    let outer_coding = file.header.coding;
    let outer_lossy_color = file.header.lossy_color;
    let declared = file.declared;
    let payloads = &parsed.payloads;
    let planar_ref = &planar;
    std::thread::scope(|scope| -> Result<(), Error> {
        let mut handles = Vec::with_capacity(image.planes.len());
        for (i, plane_buf) in image.planes.iter_mut().enumerate() {
            let (pw, ph) = planar_ref.plane_dimensions(i)?;
            let (pc, plc) = planar_ref.effective_plane_mode(i, outer_coding, outer_lossy_color);
            let sub_info = planar_ref.sub_plane_info(i, pw, ph, pc, plc);
            let payload = payloads[i];
            let stride = plane_buf.stride;
            let dst = plane_buf.data.as_mut_slice();
            handles.push(scope.spawn(move || {
                let s =
                    DecodeSession::new(DecodePolicy::default().with_output_limits(Limits::NONE));
                let _inp = s.v4_precharged()?;
                decode_subplane_into(sub_info, pc, plc, declared, payload, dst, stride, false, &s)
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| Error::Corrupt("planar worker panic"))??;
        }
        Ok(())
    })?;
    if matches!(file.pixelsum, crate::pixelsum::Table::Known(..)) {
        let slices = image.plane_slices();
        file.pixelsum.verify_planar_checked_with_provider(
            0,
            &planar,
            &slices,
            threads,
            session.hash_provider(),
            || Ok(()),
        )?;
    }
    Ok(image)
}

/// Decode a single plane `plane_index` from a planar V4 image without decoding sibling planes.
pub fn decode_plane(data: &[u8], plane_index: usize) -> Result<PlaneBuffer, crate::At<Error>> {
    decode_plane_raw(data, plane_index).map_err(|error| error.traced())
}

pub(crate) fn decode_plane_raw(data: &[u8], plane_index: usize) -> Result<PlaneBuffer, Error> {
    let mut session = DecodeSession::new(DecodePolicy::default());
    decode_plane_with_session_raw(data, plane_index, &mut session)
}

/// Decode a single plane `plane_index` under a caller-owned [`DecodeSession`].
pub fn decode_plane_with_session<C: Fn() -> bool + Sync>(
    data: &[u8],
    plane_index: usize,
    session: &mut DecodeSession<C>,
) -> Result<PlaneBuffer, crate::At<Error>> {
    decode_plane_with_session_raw(data, plane_index, session).map_err(|error| error.traced())
}

pub(crate) fn decode_plane_with_session_raw<C: Fn() -> bool + Sync>(
    data: &[u8],
    plane_index: usize,
    session: &mut DecodeSession<C>,
) -> Result<PlaneBuffer, Error> {
    session.admit_input(data)?;
    let _input = session.v4_precharged()?;
    let file = crate::v4::file::parse_file(data, session)?;
    let planar = file
        .header
        .planar
        .as_ref()
        .ok_or(Error::InvalidInput("file is not a planar image"))?;
    if plane_index >= planar.plane_count() {
        return Err(Error::InvalidInput("plane index out of range"));
    }
    check_planar_limits(planar, &session.output_limits())?;
    let parsed = parse_planar_data(file.data, planar.plane_count(), false)?;
    let (pw, ph) = planar.plane_dimensions(plane_index)?;
    let stride = planar.plane_row_bytes(plane_index)?;
    let len = planar.plane_buffer_len(plane_index)?;
    let (pc, plc) =
        planar.effective_plane_mode(plane_index, file.header.coding, file.header.lossy_color);
    let sub_info = planar.sub_plane_info(plane_index, pw, ph, pc, plc);
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
    buf.resize(len, 0);
    decode_subplane_into(
        sub_info,
        pc,
        plc,
        file.declared,
        parsed.payloads[plane_index],
        &mut buf,
        stride,
        false,
        session,
    )?;
    Ok(PlaneBuffer {
        data: buf,
        width: pw,
        height: ph,
        stride,
        spec: planar.planes[plane_index],
    })
}

pub(crate) fn check_planar_limits(planar: &PlanarInfo, limits: &Limits) -> Result<(), Error> {
    let px = u64::from(planar.width)
        .checked_mul(u64::from(planar.height))
        .ok_or(Error::TooLarge)?;
    let total = planar.total_buffer_len_u64().ok_or(Error::TooLarge)?;
    let _ = usize::try_from(total).map_err(|_| Error::TooLarge)?;
    if px > limits.max_pixels || total > limits.max_bytes {
        return Err(Error::TooLarge);
    }
    Ok(())
}
