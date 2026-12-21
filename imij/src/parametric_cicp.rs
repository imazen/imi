//! Parametric CICP color extension (`HEADER_PARAMETRIC_CICP = 31`, `Feature::ParametricCicp = 37`).
//!
//! Wire-compatible bit-for-bit with `zenpixels 0.6.0` (`CicpTag` / `CustomPrimaries` /
//! `Gamma` / `HlgRendering` / `Chromaticity` / `PerceptualSpace`) and the ICC.1:2022 §10.3
//! 2026-10-19 `cicpType` custom-primaries amendment.

use alloc::vec::Vec;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::num::NonZeroU32;

use crate::{ByteReader, Channels, Cicp, Coding, Error, put_varint};

pub(crate) const FLAG_CUSTOM_PRIMARIES: u64 = 1 << 0;
pub(crate) const FLAG_CUSTOM_GAMMA: u64 = 1 << 1;
pub(crate) const FLAG_HLG_RENDERING: u64 = 1 << 2;
pub(crate) const FLAG_WHITE_POINT: u64 = 1 << 3;
pub(crate) const FLAG_PERCEPTUAL_SPACE: u64 = 1 << 4;
const FLAGS_KNOWN: u64 = 0x1F;

/// Validated CIE 1931 `(x, y)` chromaticity coordinate with bit-exact equality and hashing.
#[derive(Clone, Copy, Debug)]
pub struct Chromaticity {
    x: f32,
    y: f32,
}

impl Chromaticity {
    /// CIE 1931 D65 standard illuminant `(0.3127, 0.3290)`.
    pub const D65: Self = Self {
        x: 0.3127,
        y: 0.3290,
    };
    /// CIE 1931 D60 ACES illuminant `(0.32168, 0.33767)`.
    pub const D60: Self = Self {
        x: 0.32168,
        y: 0.33767,
    };
    /// CIE 1931 D50 ICC PCS illuminant `(0.3457, 0.3585)`.
    pub const D50: Self = Self {
        x: 0.3457,
        y: 0.3585,
    };
    /// SMPTE RP 431-2 DCI theater white point `(0.314, 0.351)`.
    pub const DCI: Self = Self { x: 0.314, y: 0.351 };
    /// CIE Standard Illuminant C `(0.310, 0.316)`.
    pub const C: Self = Self { x: 0.310, y: 0.316 };
    /// Equal-energy illuminant E `(1/3, 1/3)`.
    pub const E: Self = Self {
        x: 1.0 / 3.0,
        y: 1.0 / 3.0,
    };

    /// Validate and construct a physical CIE 1931 `(x, y)` chromaticity coordinate
    /// (`x > 0`, `y > 0`, `x + y < 1`, finite).
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32) -> Option<Self> {
        if !x.is_finite() || !y.is_finite() || x <= 0.0 || y <= 0.0 || (x + y) >= 1.0 {
            return None;
        }
        Some(Self { x, y })
    }

    /// Validate and construct an unbounded RGB primary coordinate (`|x|, |y| <= 4.0`, finite),
    /// permitting boundary (`y == 0`) and virtual primaries (such as ACES AP0 `y_B = -0.0770`).
    #[inline]
    #[must_use]
    pub const fn new_unbounded_primary(x: f32, y: f32) -> Option<Self> {
        if !x.is_finite() || !y.is_finite() || x < -4.0 || x > 4.0 || y < -4.0 || y > 4.0 {
            return None;
        }
        let x = if x == 0.0 { 0.0 } else { x };
        let y = if y == 0.0 { 0.0 } else { y };
        Some(Self { x, y })
    }

    /// Decode a physical CIE 1931 `(x, y)` chromaticity from two ICC `s15Fixed16Number` values.
    #[inline]
    #[must_use]
    pub const fn from_s15fixed16(x: i32, y: i32) -> Option<Self> {
        Self::new((x as f64 / 65536.0) as f32, (y as f64 / 65536.0) as f32)
    }

    /// Decode an unbounded primary coordinate from two ICC `s15Fixed16Number` values.
    #[inline]
    #[must_use]
    pub const fn from_s15fixed16_unbounded_primary(x: i32, y: i32) -> Option<Self> {
        Self::new_unbounded_primary((x as f64 / 65536.0) as f32, (y as f64 / 65536.0) as f32)
    }

    /// Encode this chromaticity as a pair of ICC `s15Fixed16Number` values (`round(v * 65536)`).
    #[inline]
    #[must_use]
    pub const fn to_s15fixed16(self) -> (i32, i32) {
        (round_s15fixed16(self.x), round_s15fixed16(self.y))
    }

    /// Decode a physical white point from 8 big-endian bytes (`[xw, yw]` as `s15Fixed16Number`).
    #[inline]
    #[must_use]
    pub const fn from_wire_bytes(bytes: [u8; 8]) -> Option<Self> {
        Self::from_s15fixed16(
            i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            i32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        )
    }

    /// Encode this chromaticity as 8 big-endian bytes (`[x, y]` as `s15Fixed16Number`).
    #[inline]
    #[must_use]
    pub const fn to_wire_bytes(self) -> [u8; 8] {
        let (x, y) = self.to_s15fixed16();
        let xb = x.to_be_bytes();
        let yb = y.to_be_bytes();
        [xb[0], xb[1], xb[2], xb[3], yb[0], yb[1], yb[2], yb[3]]
    }

    /// Chromaticity `x` coordinate.
    #[inline]
    #[must_use]
    pub const fn x(self) -> f32 {
        self.x
    }

    /// Chromaticity `y` coordinate.
    #[inline]
    #[must_use]
    pub const fn y(self) -> f32 {
        self.y
    }

    /// Tuple `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn xy(self) -> (f32, f32) {
        (self.x, self.y)
    }
}

#[inline]
const fn round_s15fixed16(v: f32) -> i32 {
    let scaled = (v as f64) * 65536.0;
    if scaled >= 0.0 {
        (scaled + 0.5) as i32
    } else {
        (scaled - 0.5) as i32
    }
}

impl PartialEq for Chromaticity {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.x.to_bits() == other.x.to_bits() && self.y.to_bits() == other.y.to_bits()
    }
}
impl Eq for Chromaticity {}
impl Hash for Chromaticity {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.x.to_bits().hash(state);
        self.y.to_bits().hash(state);
    }
}

/// Validated custom tristimulus RGB primaries and white point, wire-compatible with
/// `zenpixels::CustomPrimaries` and the ICC.1:2022 §10.3 `cicpType` amendment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CustomPrimaries {
    r: Chromaticity,
    g: Chromaticity,
    b: Chromaticity,
    white: Chromaticity,
}

impl CustomPrimaries {
    /// ACES2065-1 (SMPTE ST 2065-1) AP0 primaries with D60 white point (`y_B = -0.0770`).
    pub const ACES_AP0: Self = match Self::new(
        (0.7347, 0.2653),
        (0.0, 1.0),
        (0.0001, -0.0770),
        (0.32168, 0.33767),
    ) {
        Some(cp) => cp,
        None => unreachable!(),
    };

    /// ACEScg (Academy S-2014-004) AP1 primaries with D60 white point.
    pub const ACES_CG: Self = match Self::new(
        (0.713, 0.293),
        (0.165, 0.830),
        (0.128, 0.044),
        (0.32168, 0.33767),
    ) {
        Some(cp) => cp,
        None => unreachable!(),
    };

    /// ProPhoto RGB / ROMM RGB (ISO 22028-2) primaries with D50 white point.
    pub const PROPHOTO_RGB: Self = match Self::new(
        (0.7347, 0.2653),
        (0.1596, 0.8404),
        (0.0366, 0.0001),
        (0.3457, 0.3585),
    ) {
        Some(cp) => cp,
        None => unreachable!(),
    };

    /// Adobe RGB (1998) primaries with D65 white point.
    pub const ADOBE_RGB: Self =
        match Self::new((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), (0.3127, 0.3290)) {
            Some(cp) => cp,
            None => unreachable!(),
        };

    /// Construct validated custom primaries, verifying a physical white point,
    /// bounded primary coordinates, and an invertible RGB -> XYZ matrix.
    #[must_use]
    pub const fn new(
        r: (f32, f32),
        g: (f32, f32),
        b: (f32, f32),
        white: (f32, f32),
    ) -> Option<Self> {
        let (Some(r), Some(g), Some(b), Some(white)) = (
            Chromaticity::new_unbounded_primary(r.0, r.1),
            Chromaticity::new_unbounded_primary(g.0, g.1),
            Chromaticity::new_unbounded_primary(b.0, b.1),
            Chromaticity::new(white.0, white.1),
        ) else {
            return None;
        };
        let cp = Self { r, g, b, white };
        let Some(m) = rgb_to_xyz_from_xy(cp.r.xy(), cp.g.xy(), cp.b.xy(), cp.white.xy()) else {
            return None;
        };
        if inv3_f64(m).is_none() {
            return None;
        }
        Some(cp)
    }

    /// Construct validated custom primaries from eight ICC `s15Fixed16Number` values
    /// `[xR, yR, xG, yG, xB, yB, xw, yw]`.
    #[must_use]
    pub const fn from_s15fixed16(coords: [i32; 8]) -> Option<Self> {
        let (Some(r), Some(g), Some(b), Some(white)) = (
            Chromaticity::from_s15fixed16_unbounded_primary(coords[0], coords[1]),
            Chromaticity::from_s15fixed16_unbounded_primary(coords[2], coords[3]),
            Chromaticity::from_s15fixed16_unbounded_primary(coords[4], coords[5]),
            Chromaticity::from_s15fixed16(coords[6], coords[7]),
        ) else {
            return None;
        };
        let cp = Self { r, g, b, white };
        let Some(m) = rgb_to_xyz_from_xy(cp.r.xy(), cp.g.xy(), cp.b.xy(), cp.white.xy()) else {
            return None;
        };
        if inv3_f64(m).is_none() {
            return None;
        }
        Some(cp)
    }

    /// Encode as eight ICC `s15Fixed16Number` values `[xR, yR, xG, yG, xB, yB, xw, yw]`.
    #[inline]
    #[must_use]
    pub const fn to_s15fixed16(self) -> [i32; 8] {
        let (xr, yr) = self.r.to_s15fixed16();
        let (xg, yg) = self.g.to_s15fixed16();
        let (xb, yb) = self.b.to_s15fixed16();
        let (xw, yw) = self.white.to_s15fixed16();
        [xr, yr, xg, yg, xb, yb, xw, yw]
    }

    /// Decode the 32-byte big-endian ICC `cicpType` custom-primaries extension.
    #[must_use]
    pub const fn from_cicp_extension_bytes(bytes: [u8; 32]) -> Option<Self> {
        Self::from_s15fixed16([
            i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            i32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            i32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            i32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            i32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            i32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
            i32::from_be_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
            i32::from_be_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]),
        ])
    }

    /// Encode the 32-byte big-endian ICC `cicpType` custom-primaries extension.
    #[must_use]
    pub const fn to_cicp_extension_bytes(self) -> [u8; 32] {
        let v = self.to_s15fixed16();
        let mut out = [0u8; 32];
        let mut i = 0;
        while i < 8 {
            let b = v[i].to_be_bytes();
            out[i * 4] = b[0];
            out[i * 4 + 1] = b[1];
            out[i * 4 + 2] = b[2];
            out[i * 4 + 3] = b[3];
            i += 1;
        }
        out
    }

    /// Red primary `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn red(self) -> Chromaticity {
        self.r
    }

    /// Green primary `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn green(self) -> Chromaticity {
        self.g
    }

    /// Blue primary `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn blue(self) -> Chromaticity {
        self.b
    }

    /// White point `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn white_point(self) -> Chromaticity {
        self.white
    }

    /// CIE luminance row `[w_r, w_g, w_b]` of the RGB-to-XYZ matrix for these
    /// validated primaries and white point.
    #[inline]
    pub(crate) const fn luminance_weights(self) -> [f64; 3] {
        match rgb_to_xyz_from_xy(self.r.xy(), self.g.xy(), self.b.xy(), self.white.xy()) {
            Some(m) => m[1],
            None => unreachable!(),
        }
    }
}

/// Validated pure decoding (EOTF) gamma exponent (`L = v^gamma`, `0.0 < gamma <= 100.0`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Gamma(NonZeroU32);

impl fmt::Debug for Gamma {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Gamma").field(&self.exponent()).finish()
    }
}

impl Gamma {
    /// Adobe RGB (1998) pure decoding gamma `563 / 256` (`2.19921875`).
    pub const ADOBE_RGB: Self = match Self::new(563.0 / 256.0) {
        Some(g) => g,
        None => unreachable!(),
    };
    /// Standard pure decoding gamma `2.2`.
    pub const GAMMA_2_2: Self = match Self::new(2.2) {
        Some(g) => g,
        None => unreachable!(),
    };
    /// Pure power decoding gamma `2.6`.
    pub const DCI_2_6: Self = match Self::new(2.6) {
        Some(g) => g,
        None => unreachable!(),
    };
    /// Pure decoding gamma `2.8`.
    pub const GAMMA_2_8: Self = match Self::new(2.8) {
        Some(g) => g,
        None => unreachable!(),
    };
    /// Legacy pure decoding gamma `1.8`.
    pub const GAMMA_1_8: Self = match Self::new(1.8) {
        Some(g) => g,
        None => unreachable!(),
    };

    /// Construct a validated decoding gamma (`0.0 < exponent <= 100.0`, finite).
    #[inline]
    #[must_use]
    pub const fn new(exponent: f32) -> Option<Self> {
        if !exponent.is_finite() || exponent <= 0.0 || exponent > 100.0 {
            return None;
        }
        match NonZeroU32::new(exponent.to_bits()) {
            Some(bits) => Some(Self(bits)),
            None => None,
        }
    }

    /// Decoding (EOTF) exponent `gamma` where `L = v^gamma`.
    #[inline]
    #[must_use]
    pub const fn exponent(self) -> f32 {
        f32::from_bits(self.0.get())
    }

    /// Big-endian IEEE 754 binary32 wire bytes.
    #[inline]
    #[must_use]
    pub const fn to_be_bytes(self) -> [u8; 4] {
        self.0.get().to_be_bytes()
    }

    /// Decode from big-endian IEEE 754 binary32 wire bytes.
    #[inline]
    #[must_use]
    pub const fn from_be_bytes(bytes: [u8; 4]) -> Option<Self> {
        Self::new(f32::from_be_bytes(bytes))
    }
}

/// Explicit HLG display rendering conditions (`peak_nits`, `black_nits`, `system_gamma`),
/// wire-compatible with `zenpixels::hdr::HlgRendering`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct HlgRendering {
    peak_bits: u32,
    black_bits: u32,
    gamma_bits: u32,
}

impl fmt::Debug for HlgRendering {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HlgRendering")
            .field("peak_nits", &self.peak_nits())
            .field("black_nits", &self.black_nits())
            .field("system_gamma", &self.system_gamma())
            .finish()
    }
}

impl HlgRendering {
    /// Reference ideal-black 1000-nit HLG display rendering (`1000.0, 0.0, 1.2`).
    pub const REFERENCE_1000_NIT: Self = Self {
        peak_bits: 1000.0f32.to_bits(),
        black_bits: 0.0f32.to_bits(),
        gamma_bits: 1.2f32.to_bits(),
    };

    /// Validate and construct HLG rendering parameters:
    /// - `peak_nits`: finite, `> 0.0`
    /// - `black_nits`: finite, `0.0 <= black_nits <= 0.01 * peak_nits` (rejects `-0.0`)
    /// - `system_gamma`: finite, `0.5 <= system_gamma <= 3.0`
    #[must_use]
    pub const fn new(peak_nits: f32, black_nits: f32, system_gamma: f32) -> Option<Self> {
        if !peak_nits.is_finite()
            || peak_nits <= 0.0
            || !black_nits.is_finite()
            || black_nits < 0.0
            || black_nits.is_sign_negative()
            || black_nits > peak_nits * 0.01
            || !system_gamma.is_finite()
            || system_gamma < 0.5
            || system_gamma > 3.0
        {
            return None;
        }
        Some(Self {
            peak_bits: peak_nits.to_bits(),
            black_bits: black_nits.to_bits(),
            gamma_bits: system_gamma.to_bits(),
        })
    }

    /// Display peak luminance in cd/m².
    #[inline]
    #[must_use]
    pub const fn peak_nits(self) -> f32 {
        f32::from_bits(self.peak_bits)
    }

    /// Display black luminance in cd/m².
    #[inline]
    #[must_use]
    pub const fn black_nits(self) -> f32 {
        f32::from_bits(self.black_bits)
    }

    /// Surround-adjusted HLG system gamma.
    #[inline]
    #[must_use]
    pub const fn system_gamma(self) -> f32 {
        f32::from_bits(self.gamma_bits)
    }

    /// Encode to 12 big-endian bytes (`peak_nits`, `black_nits`, `system_gamma`).
    #[must_use]
    pub const fn to_wire_bytes(self) -> [u8; 12] {
        let p = self.peak_bits.to_be_bytes();
        let b = self.black_bits.to_be_bytes();
        let g = self.gamma_bits.to_be_bytes();
        [
            p[0], p[1], p[2], p[3], b[0], b[1], b[2], b[3], g[0], g[1], g[2], g[3],
        ]
    }

    /// Decode and strictly validate from 12 big-endian bytes.
    #[must_use]
    pub const fn from_wire_bytes(bytes: [u8; 12]) -> Option<Self> {
        let peak = f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let black = f32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let gamma = f32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        Self::new(peak, black, gamma)
    }
}

/// Perceptual / cylindrical native color spaces beyond Oklab (`HEADER_PARAMETRIC_CICP` bit 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum PerceptualSpace {
    /// Polar Oklab (`[L, C, h_deg]`).
    Oklch = 0,
    /// CIE 1976 `L*a*b*` (D65).
    CieLab = 1,
    /// Polar CIE `L*C*h°` (D65).
    CieLch = 2,
    /// Perceptual HDR `Jzazbz`.
    Jzazbz = 3,
    /// Polar `Jzczhz`.
    Jzczhz = 4,
    /// Cylindrical HSL over sRGB.
    Hsl = 5,
    /// Cylindrical HSV over sRGB.
    Hsv = 6,
}

impl PerceptualSpace {
    /// Decode wire discriminant `0..=6`; unknown values return `Error::Unsupported`.
    pub const fn from_wire(byte: u8) -> Result<Self, Error> {
        Ok(match byte {
            0 => Self::Oklch,
            1 => Self::CieLab,
            2 => Self::CieLch,
            3 => Self::Jzazbz,
            4 => Self::Jzczhz,
            5 => Self::Hsl,
            6 => Self::Hsv,
            _ => return Err(Error::Unsupported("unknown perceptual color space")),
        })
    }
}

/// Parametric CICP extension carried by `HEADER_PARAMETRIC_CICP = 31`, `gMAP` bit 2,
/// and `PlaneSet` directory record `103`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ParametricCicp {
    custom_primaries: Option<CustomPrimaries>,
    custom_gamma: Option<Gamma>,
    hlg_rendering: Option<HlgRendering>,
    white_point: Option<Chromaticity>,
    perceptual_space: Option<PerceptualSpace>,
}

impl ParametricCicp {
    /// Empty parametric CICP builder (must set at least one field before encoding).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            custom_primaries: None,
            custom_gamma: None,
            hlg_rendering: None,
            white_point: None,
            perceptual_space: None,
        }
    }

    /// Shorthand for a parametric CICP specifying custom primaries only.
    #[must_use]
    pub const fn from_custom_primaries(primaries: CustomPrimaries) -> Self {
        Self::new().with_custom_primaries(primaries)
    }

    /// Shorthand for a parametric CICP specifying a custom decoding gamma only.
    #[must_use]
    pub const fn from_gamma(gamma: Gamma) -> Self {
        Self::new().with_custom_gamma(gamma)
    }

    /// Shorthand for a parametric CICP specifying HLG display rendering parameters.
    #[must_use]
    pub const fn from_hlg_rendering(hlg: HlgRendering) -> Self {
        Self::new().with_hlg_rendering(hlg)
    }

    /// Shorthand for a parametric CICP specifying an explicit XYZ or Gray white point.
    #[must_use]
    pub const fn from_white_point(white_point: Chromaticity) -> Self {
        Self::new().with_white_point(white_point)
    }

    /// Shorthand for a parametric CICP specifying a perceptual native space (`bit 4`).
    #[must_use]
    pub const fn from_perceptual_space(space: PerceptualSpace) -> Self {
        Self::new().with_perceptual_space(space)
    }

    /// Attach custom primaries (requires `cicp.color_primaries == 2`, mutually exclusive
    /// with `white_point` and `perceptual_space`).
    #[must_use]
    pub const fn with_custom_primaries(mut self, primaries: CustomPrimaries) -> Self {
        self.custom_primaries = Some(primaries);
        self
    }

    /// Attach a custom decoding gamma (requires `cicp.transfer_characteristics == 2`,
    /// mutually exclusive with `hlg_rendering` and `perceptual_space`).
    #[must_use]
    pub const fn with_custom_gamma(mut self, gamma: Gamma) -> Self {
        self.custom_gamma = Some(gamma);
        self
    }

    /// Attach HLG display rendering parameters (requires `cicp.transfer_characteristics == 18`,
    /// mutually exclusive with `custom_gamma` and `perceptual_space`).
    #[must_use]
    pub const fn with_hlg_rendering(mut self, hlg: HlgRendering) -> Self {
        self.hlg_rendering = Some(hlg);
        self
    }

    /// Attach an explicit white point for XYZ (`CP == 10`) or achromatic Gray (`CP == 2`),
    /// mutually exclusive with `custom_primaries` and `perceptual_space`.
    #[must_use]
    pub const fn with_white_point(mut self, white_point: Chromaticity) -> Self {
        self.white_point = Some(white_point);
        self
    }

    /// Attach a perceptual color space identity (mutually exclusive with all other bits;
    /// valid only on `Channels::Perceptual` / `PerceptualAlpha`).
    #[must_use]
    pub const fn with_perceptual_space(mut self, space: PerceptualSpace) -> Self {
        self.perceptual_space = Some(space);
        self
    }

    /// Whether no fields are set.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.custom_primaries.is_none()
            && self.custom_gamma.is_none()
            && self.hlg_rendering.is_none()
            && self.white_point.is_none()
            && self.perceptual_space.is_none()
    }

    /// Custom tristimulus RGB primaries, if present.
    #[must_use]
    pub const fn custom_primaries(&self) -> Option<CustomPrimaries> {
        self.custom_primaries
    }

    /// Custom decoding gamma exponent, if present.
    #[must_use]
    pub const fn custom_gamma(&self) -> Option<Gamma> {
        self.custom_gamma
    }

    /// Explicit HLG display rendering conditions, if present.
    #[must_use]
    pub const fn hlg_rendering(&self) -> Option<HlgRendering> {
        self.hlg_rendering
    }

    /// Explicit XYZ or Gray white point, if present.
    #[must_use]
    pub const fn white_point(&self) -> Option<Chromaticity> {
        self.white_point
    }

    /// Perceptual native color space, if present.
    #[must_use]
    pub const fn perceptual_space(&self) -> Option<PerceptualSpace> {
        self.perceptual_space
    }

    pub(crate) fn flags(&self) -> u64 {
        let mut f = 0u64;
        if self.custom_primaries.is_some() {
            f |= FLAG_CUSTOM_PRIMARIES;
        }
        if self.custom_gamma.is_some() {
            f |= FLAG_CUSTOM_GAMMA;
        }
        if self.hlg_rendering.is_some() {
            f |= FLAG_HLG_RENDERING;
        }
        if self.white_point.is_some() {
            f |= FLAG_WHITE_POINT;
        }
        if self.perceptual_space.is_some() {
            f |= FLAG_PERCEPTUAL_SPACE;
        }
        f
    }

    fn check_internal_exclusivity(flags: u64) -> Result<(), Error> {
        if flags == 0 {
            return Err(Error::Corrupt("empty parametric CICP"));
        }
        if flags & !FLAGS_KNOWN != 0 {
            return Err(Error::Unsupported("unknown parametric CICP flags"));
        }
        if flags & FLAG_PERCEPTUAL_SPACE != 0 && (flags & !FLAG_PERCEPTUAL_SPACE) != 0 {
            return Err(Error::Corrupt(
                "parametric CICP perceptual_space is mutually exclusive with other fields",
            ));
        }
        if flags & FLAG_CUSTOM_PRIMARIES != 0 && flags & FLAG_WHITE_POINT != 0 {
            return Err(Error::Corrupt(
                "parametric CICP custom_primaries and white_point are mutually exclusive",
            ));
        }
        if flags & FLAG_CUSTOM_GAMMA != 0 && flags & FLAG_HLG_RENDERING != 0 {
            return Err(Error::Corrupt(
                "parametric CICP custom_gamma and hlg_rendering are mutually exclusive",
            ));
        }
        Ok(())
    }

    /// Encode this record's wire payload.
    pub(crate) fn encode(&self, out: &mut Vec<u8>) -> Result<(), Error> {
        let flags = self.flags();
        Self::check_internal_exclusivity(flags).map_err(|e| match e {
            Error::Corrupt(m) => Error::InvalidInput(m),
            other => other,
        })?;
        put_varint(out, flags);
        if let Some(cp) = self.custom_primaries {
            out.extend_from_slice(&cp.to_cicp_extension_bytes());
        }
        if let Some(g) = self.custom_gamma {
            out.extend_from_slice(&g.to_be_bytes());
        }
        if let Some(hlg) = self.hlg_rendering {
            out.extend_from_slice(&hlg.to_wire_bytes());
        }
        if let Some(wp) = self.white_point {
            out.extend_from_slice(&wp.to_wire_bytes());
        }
        if let Some(ps) = self.perceptual_space {
            out.push(ps as u8);
        }
        Ok(())
    }

    /// Decode and validate a `HEADER_PARAMETRIC_CICP` payload.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, Error> {
        let mut r = ByteReader::new(bytes);
        let flags = r.varint()?;
        Self::check_internal_exclusivity(flags)?;
        let custom_primaries = if flags & FLAG_CUSTOM_PRIMARIES != 0 {
            let raw: [u8; 32] = r
                .bytes(32)?
                .try_into()
                .map_err(|_| Error::Corrupt("truncated parametric CICP primaries"))?;
            Some(
                CustomPrimaries::from_cicp_extension_bytes(raw)
                    .ok_or(Error::Corrupt("invalid parametric CICP primaries"))?,
            )
        } else {
            None
        };
        let custom_gamma = if flags & FLAG_CUSTOM_GAMMA != 0 {
            let raw: [u8; 4] = r
                .bytes(4)?
                .try_into()
                .map_err(|_| Error::Corrupt("truncated parametric CICP gamma"))?;
            Some(Gamma::from_be_bytes(raw).ok_or(Error::Corrupt("invalid parametric CICP gamma"))?)
        } else {
            None
        };
        let hlg_rendering = if flags & FLAG_HLG_RENDERING != 0 {
            let raw: [u8; 12] = r
                .bytes(12)?
                .try_into()
                .map_err(|_| Error::Corrupt("truncated parametric CICP HLG rendering"))?;
            Some(
                HlgRendering::from_wire_bytes(raw)
                    .ok_or(Error::Corrupt("invalid parametric CICP HLG rendering"))?,
            )
        } else {
            None
        };
        let white_point = if flags & FLAG_WHITE_POINT != 0 {
            let raw: [u8; 8] = r
                .bytes(8)?
                .try_into()
                .map_err(|_| Error::Corrupt("truncated parametric CICP white point"))?;
            Some(
                Chromaticity::from_wire_bytes(raw)
                    .ok_or(Error::Corrupt("invalid parametric CICP white point"))?,
            )
        } else {
            None
        };
        let perceptual_space = if flags & FLAG_PERCEPTUAL_SPACE != 0 {
            Some(PerceptualSpace::from_wire(r.u8()?)?)
        } else {
            None
        };
        if r.remaining() != 0 {
            return Err(Error::Corrupt("parametric CICP trailing bytes"));
        }
        Ok(Self {
            custom_primaries,
            custom_gamma,
            hlg_rendering,
            white_point,
            perceptual_space,
        })
    }

    /// Validate parametric CICP against packed header CICP, channel layout, and coding.
    pub(crate) fn validate_for_packed(
        &self,
        cicp: Cicp,
        channels: Channels,
        coding: Coding,
    ) -> Result<(), Error> {
        Self::check_internal_exclusivity(self.flags())?;
        let is_perceptual = matches!(channels, Channels::Perceptual | Channels::PerceptualAlpha);
        let is_gray = matches!(channels, Channels::Gray | Channels::GrayAlpha);
        let forbids_rgb_gray_params = matches!(
            channels,
            Channels::Scalar
                | Channels::Cmyk
                | Channels::Oklab
                | Channels::OklabAlpha
                | Channels::Perceptual
                | Channels::PerceptualAlpha
        );
        if self.perceptual_space.is_some() {
            if !is_perceptual || cicp != Cicp::UNSPECIFIED || coding != Coding::Lossless {
                return Err(Error::Corrupt(
                    "parametric CICP perceptual_space requires Perceptual channels, unspecified CICP, and lossless coding",
                ));
            }
            return Ok(());
        }
        if is_perceptual {
            return Err(Error::Corrupt(
                "Perceptual channels require parametric CICP perceptual_space",
            ));
        }
        if forbids_rgb_gray_params {
            return Err(Error::Corrupt(
                "parametric CICP color fields forbidden on this channel model",
            ));
        }
        self.validate_color_fields(cicp, is_gray)
    }

    /// Validate parametric CICP color fields (bits 0..=3) against a `Cicp` tuple.
    /// `allow_gray_white_point` enables `bit 3` (`white_point`) when `CP == 2`
    /// (for achromatic Gray/GrayAlpha or mono planar `Y`).
    pub(crate) fn validate_color_fields(
        &self,
        cicp: Cicp,
        allow_gray_white_point: bool,
    ) -> Result<(), Error> {
        Self::check_internal_exclusivity(self.flags())?;
        if self.perceptual_space.is_some() {
            return Err(Error::Corrupt(
                "parametric CICP perceptual_space is not valid here",
            ));
        }
        if self.custom_primaries.is_some() && cicp.color_primaries != 2 {
            return Err(Error::Corrupt(
                "parametric CICP custom_primaries requires CICP color_primaries == 2",
            ));
        }
        if self.custom_gamma.is_some() && cicp.transfer_characteristics != 2 {
            return Err(Error::Corrupt(
                "parametric CICP custom_gamma requires CICP transfer_characteristics == 2",
            ));
        }
        if self.hlg_rendering.is_some() && cicp.transfer_characteristics != 18 {
            return Err(Error::Corrupt(
                "parametric CICP hlg_rendering requires CICP transfer_characteristics == 18",
            ));
        }
        if self.white_point.is_some() {
            let ok =
                cicp.color_primaries == 10 || (allow_gray_white_point && cicp.color_primaries == 2);
            if !ok {
                return Err(Error::Corrupt(
                    "parametric CICP white_point requires XYZ (CP=10) or Gray (CP=2)",
                ));
            }
        }
        Ok(())
    }
}

const fn rgb_to_xyz_from_xy(
    r: (f32, f32),
    g: (f32, f32),
    b: (f32, f32),
    white: (f32, f32),
) -> Option<[[f64; 3]; 3]> {
    let (rx, ry) = (r.0 as f64, r.1 as f64);
    let (gx, gy) = (g.0 as f64, g.1 as f64);
    let (bx, by) = (b.0 as f64, b.1 as f64);
    let (wx, wy) = (white.0 as f64, white.1 as f64);
    if wy <= 0.0 || wx <= 0.0 || (wx + wy) >= 1.0 {
        return None;
    }
    let q = [
        [rx, gx, bx],
        [ry, gy, by],
        [1.0 - rx - ry, 1.0 - gx - gy, 1.0 - bx - by],
    ];
    let Some(q_inv) = inv3_f64(q) else {
        return None;
    };
    let w = [wx / wy, 1.0, (1.0 - wx - wy) / wy];
    let t = mul3_vec_f64(q_inv, w);
    if !t[0].is_finite()
        || !t[1].is_finite()
        || !t[2].is_finite()
        || t[0].abs() < 1e-9
        || t[1].abs() < 1e-9
        || t[2].abs() < 1e-9
    {
        return None;
    }
    let m = [
        [q[0][0] * t[0], q[0][1] * t[1], q[0][2] * t[2]],
        [q[1][0] * t[0], q[1][1] * t[1], q[1][2] * t[2]],
        [q[2][0] * t[0], q[2][1] * t[1], q[2][2] * t[2]],
    ];
    let mut row = 0;
    while row < 3 {
        let mut col = 0;
        while col < 3 {
            if !m[row][col].is_finite() {
                return None;
            }
            col += 1;
        }
        row += 1;
    }
    Some(m)
}

const fn inv3_f64(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let a = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let b = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * a + m[0][1] * b + m[0][2] * c;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            a * inv,
            -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            b * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv,
        ],
        [
            c * inv,
            -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ])
}

const fn mul3_vec_f64(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}
