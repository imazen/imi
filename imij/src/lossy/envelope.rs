//! The lossy head's parameters (SPEC 2.8): a presence mask whose clear bits
//! take the frozen defaults, the quantizer scale, then the fields that
//! differ from their defaults in presence-bit order. Bit 4 says a head
//! record list follows the entropy tables (the head parser reads it).
#[cfg(all(feature = "encode", not(feature = "std")))]
use num_traits::Float as _;

use super::*;

/// Base matrix ids of the Lossy 0.4 dequantization (feature
/// `dequant_presets`: 3, 4 and 5; `explicit_tables`: 63). Lab builds add
/// the tablemath study's probes 6-9, presets that did not qualify and are
/// never written unless an encoder asks for them; lab readers keep the
/// study's files reproducible.
#[cfg(feature = "lab")]
pub(crate) const MATRIX_PRESETS: core::ops::RangeInclusive<u8> = 3..=9;
/// Base matrix ids of the Lossy 0.4 dequantization (feature
/// `dequant_presets`: 3, 4 and 5; `explicit_tables`: 63).
#[cfg(not(feature = "lab"))]
pub(crate) const MATRIX_PRESETS: core::ops::RangeInclusive<u8> = 3..=5;
pub(crate) const MATRIX_EXPLICIT: u8 = 63;
/// Highest preset id ([`MATRIX_PRESETS`]' end).
#[cfg(feature = "lab")]
#[cfg(feature = "encode")]
pub(crate) const MATRIX_LAST_PRESET: u8 = 9;
/// Highest preset id ([`MATRIX_PRESETS`]' end).
#[cfg(not(feature = "lab"))]
#[cfg(feature = "encode")]
pub(crate) const MATRIX_LAST_PRESET: u8 = 5;

#[cfg(feature = "encode")]
fn floats(out: &mut Vec<u8>, values: &[f32]) {
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}
pub(super) fn defaults(color: LossyColor, kind: InputKind) -> [f32; 3] {
    if kind == InputKind::U16 && color == LossyColor::YCoCg {
        [1.0 / 257.0; 3]
    } else {
        color.default_scales()
    }
}
pub(super) fn default_matrix(color: LossyColor) -> u8 {
    if color == LossyColor::Xyb { 2 } else { 0 }
}
fn read_f32(r: &mut impl crate::parse::payload::HeadInput) -> Result<f32, Error> {
    Ok(f32::from_le_bytes(r.bytes(4)?.try_into().unwrap()))
}

/// The head's parameters.
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Params {
    pub scale: [f32; 3],
    pub qp: QParams,
    pub entropy: LossyEntropy,
    /// Compact rANS restart states.
    pub compact: bool,
    pub seed: crate::seeds::Selection,
    /// A head record list follows the entropy tables.
    pub records: bool,
}

/// Explicit base tables (Lossy 0.4, matrix [`MATRIX_EXPLICIT`]): a header
/// byte (bits 0-1: 0 three tables, 1 channel 2 shares channel 1's, 2 one
/// table; bits 2-4: precision p, each value in units of 2^-p; bits 5-7 zero),
/// then each table's 64 values in zigzag order, each in 1..=65535 units: the
/// first as a varint, the others as zigzag-signed varint deltas from the
/// previous value. The encoder writes each table at the finest precision
/// whose values all fit.
#[cfg(feature = "encode")]
pub(super) fn write_explicit(out: &mut Vec<u8>, t: &[[f32; 64]; 3]) {
    let same =
        |a: &[f32; 64], b: &[f32; 64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let share = if same(&t[0], &t[1]) && same(&t[1], &t[2]) {
        2
    } else if same(&t[1], &t[2]) {
        1
    } else {
        0
    };
    let n = [3, 2, 1][share];
    let max = t[..n].iter().flatten().fold(0.0f32, |m, &v| m.max(v));
    let p = (0..=6u8)
        .rev()
        .find(|&p| max * (1u32 << p) as f32 <= 65535.0)
        .unwrap_or(0);
    out.push(share as u8 | p << 2);
    for tc in &t[..n] {
        let mut prev = 0i64;
        for (z, &i) in coef::ZIGZAG.iter().enumerate() {
            let v = ((tc[i as usize] * (1u32 << p) as f32).round() as i64).clamp(1, 65535);
            if z == 0 {
                put_varint(out, v as u64);
            } else {
                let d = v - prev;
                put_varint(out, ((d << 1) ^ (d >> 63)) as u64);
            }
            prev = v;
        }
    }
}

/// Rounds tables through the explicit-table coding ([`write_explicit`] then
/// [`read_explicit`]) so an encoder quantizes with exactly the steps a
/// decoder reads. Values the coding cannot represent are `InvalidInput`.
#[cfg(feature = "lab")]
pub(super) fn round_trip_explicit(t: [[f32; 64]; 3]) -> Result<[[f32; 64]; 3], Error> {
    if !t
        .iter()
        .flatten()
        .all(|v| v.is_finite() && *v > 0.0 && *v <= 65535.0)
    {
        return Err(Error::InvalidInput("explicit quantization table value"));
    }
    let mut buf = Vec::new();
    write_explicit(&mut buf, &t);
    read_explicit(&mut ByteReader::new(&buf))
        .map_err(|_| Error::InvalidInput("explicit quantization table value"))
}

pub(super) fn read_explicit(p: &mut ByteReader<'_>) -> Result<[[f32; 64]; 3], Error> {
    let h = p.u8()?;
    let (share, prec) = (h & 3, (h >> 2) & 7);
    if share == 3 || prec > 6 || h >> 5 != 0 {
        return Err(Error::Corrupt("explicit quantization table header"));
    }
    let n = [3, 2, 1][share as usize];
    let mut t = [[0.0f32; 64]; 3];
    let unit = 1.0 / (1u32 << prec) as f32;
    for tc in t.iter_mut().take(n) {
        let mut v = 0i64;
        for (z, &i) in coef::ZIGZAG.iter().enumerate() {
            let x = p.varint()?;
            if z == 0 {
                v = x.min(1 << 20) as i64;
            } else {
                if x >= 1 << 20 {
                    return Err(Error::Corrupt("explicit quantization table value"));
                }
                let d = (x >> 1) as i64 ^ -((x & 1) as i64);
                v += d;
            }
            if !(1..=65535).contains(&v) {
                return Err(Error::Corrupt("explicit quantization table value"));
            }
            tc[i as usize] = v as f32 * unit;
        }
    }
    for c in n..3 {
        t[c] = t[c - 1];
    }
    Ok(t)
}

/// groups, 0 one for all channels, 1 luma and chroma, 2 one per channel;
/// bit 2: two frequency bands, then a byte k in 2..=63, the high band's
/// first zigzag index; bits 3-7 zero), then per group and band the i8
/// biases for |q| = 1 and |q| >= 2, in 1/256 of a step.
#[cfg(feature = "encode")]
pub(super) fn write_bias(out: &mut Vec<u8>, b: &ReconBias) {
    let two = b.k < 64 && b.b.iter().any(|c| c[0] != c[1]);
    let groups = if b.b[0] == b.b[1] && b.b[1] == b.b[2] {
        0
    } else if b.b[1] == b.b[2] {
        1
    } else {
        2
    };
    out.push(groups | (two as u8) << 2);
    if two {
        out.push(b.k);
    }
    let chans: &[usize] = [&[0][..], &[0, 1], &[0, 1, 2]][groups as usize];
    for &c in chans {
        for band in 0..1 + two as usize {
            out.extend(b.b[c][band].map(|v| v as u8));
        }
    }
}

pub(super) fn read_bias(p: &mut ByteReader<'_>) -> Result<ReconBias, Error> {
    let h = p.u8()?;
    let groups = h & 3;
    if groups == 3 || h >> 3 != 0 {
        return Err(Error::Corrupt("reconstruction bias header"));
    }
    let two = h & 4 != 0;
    let k = if two {
        let k = p.u8()?;
        if !(2..=63).contains(&k) {
            return Err(Error::Corrupt("reconstruction bias band"));
        }
        k
    } else {
        64
    };
    let mut b = [[[0i8; 2]; 2]; 3];
    let chans: &[usize] = [&[0][..], &[0, 1], &[0, 1, 2]][groups as usize];
    for &c in chans {
        for band in 0..1 + two as usize {
            b[c][band] = [p.u8()? as i8, p.u8()? as i8];
        }
        if !two {
            b[c][1] = b[c][0];
        }
    }
    for c in chans.len()..3 {
        b[c] = b[c - 1];
    }
    Ok(ReconBias { k, b })
}

/// Signalled color transform (Lossy 0.4, head record 17): the transform id,
/// then an explicit 3x4 f32 decode matrix for id 63.
#[cfg(feature = "encode")]
pub(super) fn write_transform(out: &mut Vec<u8>, t: ColorTransform) {
    out.push(t.id());
    if let ColorTransform::Explicit(m) = t {
        floats(out, &m.iter().flatten().copied().collect::<Vec<_>>());
    }
}

pub(super) fn read_transform(r: &mut ByteReader<'_>) -> Result<ColorTransform, Error> {
    Ok(match r.u8()? {
        1 => ColorTransform::Identity,
        2 => ColorTransform::Bt601,
        3 => ColorTransform::Bt709,
        4 => ColorTransform::YCoCg,
        63 => {
            let mut m = [[0.0f32; 4]; 3];
            for row in &mut m {
                for v in row {
                    *v = read_f32(r)?;
                }
            }
            if !ColorTransform::explicit_valid(&m) {
                return Err(Error::Corrupt("color transform value"));
            }
            ColorTransform::Explicit(m)
        }
        _ => return Err(Error::Unsupported("unknown color transform")),
    })
}
