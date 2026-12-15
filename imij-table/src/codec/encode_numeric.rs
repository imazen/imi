//! Numeric and boolean column-chunk encoders (`ImiScalar`, `ImiBilevel`,
//! `ImiPlanarMasked`, `AllNull`, `ConstantInline`).

use imij::science::{ChannelCalibration, FloatBitsNodata, IntegerNodata, ScienceRecords};
use imij::{
    Channels, ImageInfo, Metadata, PlanarInfo, PlanarRole, PlaneSlice, PlaneSpec, SampleType,
    encode_planar_with_configs,
};
use whereat::at;

use super::{
    EncodedChunk, TableCompression, build_single_calb_meta, encode_planar_masked_imi,
    encode_scalar_imi, fold_1d, pad_mask, pad_repeat_le,
};
use crate::error::{TableResult, from_imij, from_imij_at};
use crate::manifest::{ChunkEncoding, ColChunkMeta, ScalarValue, f16_to_f32_bits};
use crate::schema::{Field, NullPolicy};

pub(super) trait UnsignedPrim: Copy + Ord + Into<u64> {
    fn from_u64_trunc(v: u64) -> Self;
    fn push_le(self, out: &mut Vec<u8>);
}
impl UnsignedPrim for u8 {
    fn from_u64_trunc(v: u64) -> Self {
        v as u8
    }
    fn push_le(self, out: &mut Vec<u8>) {
        out.push(self);
    }
}
impl UnsignedPrim for u16 {
    fn from_u64_trunc(v: u64) -> Self {
        v as u16
    }
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
impl UnsignedPrim for u32 {
    fn from_u64_trunc(v: u64) -> Self {
        v as u32
    }
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
impl UnsignedPrim for u64 {
    fn from_u64_trunc(v: u64) -> Self {
        v
    }
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

pub(super) fn encode_unsigned_chunk<T: UnsignedPrim>(
    field: &Field,
    values: &[T],
    valid: Option<&[u8]>,
    sample: SampleType,
    blob_key: u64,
    compression: TableCompression,
    raw_bytes: u64,
) -> TableResult<EncodedChunk> {
    let rows = values.len();
    let mut nulls = 0u64;
    let mut min_v: Option<u64> = None;
    let mut max_v: Option<u64> = None;
    for i in 0..rows {
        if valid.is_some_and(|v| v[i] == 0) {
            nulls += 1;
        } else {
            let v: u64 = values[i].into();
            min_v = Some(min_v.map_or(v, |m| m.min(v)));
            max_v = Some(max_v.map_or(v, |m| m.max(v)));
        }
    }
    if nulls == rows as u64 {
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::AllNull,
                None,
                None,
                0,
                raw_bytes,
                nulls,
                None,
                Some(0),
                None,
                None,
                None,
            ),
            blob: None,
        });
    }
    if nulls == 0 && min_v == max_v {
        let v = min_v.unwrap();
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ConstantInline,
                None,
                None,
                0,
                raw_bytes,
                0,
                None,
                Some(1),
                Some(ScalarValue::Unsigned(v)),
                Some(ScalarValue::Unsigned(v)),
                Some(ScalarValue::Unsigned(v)),
            ),
            blob: None,
        });
    }

    let (fw, fh) = fold_1d(rows, 1024);
    let total = (fw as usize) * (fh as usize);
    let sentinel = match field.null_policy() {
        NullPolicy::IntSentinelUnsigned(s) => Some(s),
        _ => None,
    };
    let sentinel_collision = nulls > 0
        && sentinel.is_some_and(|s| {
            (0..rows).any(|i| valid.is_none_or(|v| v[i] != 0) && values[i].into() == s)
        });
    let use_mask = nulls > 0 && (sentinel.is_none() || sentinel_collision);

    if use_mask {
        let valid_slice = valid.unwrap();
        let mut filled = Vec::with_capacity(rows);
        let mut last_valid = T::from_u64_trunc(min_v.unwrap_or(0));
        for i in 0..rows {
            if valid_slice[i] != 0 {
                last_valid = values[i];
                filled.push(last_valid);
            } else {
                filled.push(last_valid);
            }
        }
        let mut data_buf = Vec::with_capacity(total * sample.bytes());
        pad_repeat_le(&mut data_buf, &filled, total, T::push_le);
        let mask_buf = pad_mask(valid_slice, total);
        let blob = encode_planar_masked_imi(
            fw,
            fh,
            sample,
            &data_buf,
            &mask_buf,
            field.unit(),
            compression,
        )?;
        let cb = blob.len() as u64;
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ImiPlanarMasked,
                Some(blob_key),
                Some(fw),
                cb,
                raw_bytes,
                nulls,
                None,
                None,
                min_v.map(ScalarValue::Unsigned),
                max_v.map(ScalarValue::Unsigned),
                None,
            ),
            blob: Some(blob),
        });
    }

    let mut data_buf = Vec::with_capacity(total * sample.bytes());
    let mut padded_last = T::from_u64_trunc(0);
    let s_prim = sentinel.map(T::from_u64_trunc);
    for i in 0..rows {
        let v = if valid.is_some_and(|m| m[i] == 0) {
            s_prim.unwrap()
        } else {
            values[i]
        };
        v.push_le(&mut data_buf);
        padded_last = v;
    }
    for _ in rows..total {
        padded_last.push_le(&mut data_buf);
    }

    let info = ImageInfo::new(fw, fh, Channels::Scalar, sample);
    let meta = if (nulls > 0 && sentinel.is_some()) || field.unit().is_some() {
        let mut cal = ChannelCalibration::default();
        if let Some(u) = field.unit() {
            cal.unit = Some(u.to_owned());
        }
        if nulls > 0
            && let Some(s) = sentinel
        {
            cal.integer_nodata = Some(IntegerNodata::Unsigned(vec![s]));
        }
        build_single_calb_meta(&info, cal)?
    } else {
        Metadata::default()
    };
    let blob = encode_scalar_imi(&info, &data_buf, &meta, &compression.encoder_config(false))?;
    let cb = blob.len() as u64;
    Ok(EncodedChunk {
        meta: ColChunkMeta::new(
            field.id(),
            ChunkEncoding::ImiScalar,
            Some(blob_key),
            Some(fw),
            cb,
            raw_bytes,
            nulls,
            None,
            None,
            min_v.map(ScalarValue::Unsigned),
            max_v.map(ScalarValue::Unsigned),
            None,
        ),
        blob: Some(blob),
    })
}

pub(super) trait SignedPrim: Copy + Ord + Into<i64> {
    fn from_i64_trunc(v: i64) -> Self;
    fn push_le(self, out: &mut Vec<u8>);
}
impl SignedPrim for i8 {
    fn from_i64_trunc(v: i64) -> Self {
        v as i8
    }
    fn push_le(self, out: &mut Vec<u8>) {
        out.push(self as u8);
    }
}
impl SignedPrim for i16 {
    fn from_i64_trunc(v: i64) -> Self {
        v as i16
    }
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
impl SignedPrim for i32 {
    fn from_i64_trunc(v: i64) -> Self {
        v as i32
    }
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
impl SignedPrim for i64 {
    fn from_i64_trunc(v: i64) -> Self {
        v
    }
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

pub(super) fn encode_signed_chunk<T: SignedPrim>(
    field: &Field,
    values: &[T],
    valid: Option<&[u8]>,
    sample: SampleType,
    blob_key: u64,
    compression: TableCompression,
    raw_bytes: u64,
) -> TableResult<EncodedChunk> {
    let rows = values.len();
    let mut nulls = 0u64;
    let mut min_v: Option<i64> = None;
    let mut max_v: Option<i64> = None;
    for i in 0..rows {
        if valid.is_some_and(|v| v[i] == 0) {
            nulls += 1;
        } else {
            let v: i64 = values[i].into();
            min_v = Some(min_v.map_or(v, |m| m.min(v)));
            max_v = Some(max_v.map_or(v, |m| m.max(v)));
        }
    }
    if nulls == rows as u64 {
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::AllNull,
                None,
                None,
                0,
                raw_bytes,
                nulls,
                None,
                Some(0),
                None,
                None,
                None,
            ),
            blob: None,
        });
    }
    if nulls == 0 && min_v == max_v {
        let v = min_v.unwrap();
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ConstantInline,
                None,
                None,
                0,
                raw_bytes,
                0,
                None,
                Some(1),
                Some(ScalarValue::Signed(v)),
                Some(ScalarValue::Signed(v)),
                Some(ScalarValue::Signed(v)),
            ),
            blob: None,
        });
    }

    let (fw, fh) = fold_1d(rows, 1024);
    let total = (fw as usize) * (fh as usize);
    let sentinel = match field.null_policy() {
        NullPolicy::IntSentinelSigned(s) => Some(s),
        _ => None,
    };
    let sentinel_collision = nulls > 0
        && sentinel.is_some_and(|s| {
            (0..rows).any(|i| valid.is_none_or(|v| v[i] != 0) && values[i].into() == s)
        });
    let use_mask = nulls > 0 && (sentinel.is_none() || sentinel_collision);

    if use_mask {
        let valid_slice = valid.unwrap();
        let mut filled = Vec::with_capacity(rows);
        let mut last_valid = T::from_i64_trunc(min_v.unwrap_or(0));
        for i in 0..rows {
            if valid_slice[i] != 0 {
                last_valid = values[i];
                filled.push(last_valid);
            } else {
                filled.push(last_valid);
            }
        }
        let mut data_buf = Vec::with_capacity(total * sample.bytes());
        pad_repeat_le(&mut data_buf, &filled, total, T::push_le);
        let mask_buf = pad_mask(valid_slice, total);
        let blob = encode_planar_masked_imi(
            fw,
            fh,
            sample,
            &data_buf,
            &mask_buf,
            field.unit(),
            compression,
        )?;
        let cb = blob.len() as u64;
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ImiPlanarMasked,
                Some(blob_key),
                Some(fw),
                cb,
                raw_bytes,
                nulls,
                None,
                None,
                min_v.map(ScalarValue::Signed),
                max_v.map(ScalarValue::Signed),
                None,
            ),
            blob: Some(blob),
        });
    }

    let mut data_buf = Vec::with_capacity(total * sample.bytes());
    let mut padded_last = T::from_i64_trunc(0);
    let s_prim = sentinel.map(T::from_i64_trunc);
    for i in 0..rows {
        let v = if valid.is_some_and(|m| m[i] == 0) {
            s_prim.unwrap()
        } else {
            values[i]
        };
        v.push_le(&mut data_buf);
        padded_last = v;
    }
    for _ in rows..total {
        padded_last.push_le(&mut data_buf);
    }

    let info = ImageInfo::new(fw, fh, Channels::Scalar, sample);
    let meta = if (nulls > 0 && sentinel.is_some()) || field.unit().is_some() {
        let mut cal = ChannelCalibration::default();
        if let Some(u) = field.unit() {
            cal.unit = Some(u.to_owned());
        }
        if nulls > 0
            && let Some(s) = sentinel
        {
            cal.integer_nodata = Some(IntegerNodata::Signed(vec![s]));
        }
        build_single_calb_meta(&info, cal)?
    } else {
        Metadata::default()
    };
    let blob = encode_scalar_imi(&info, &data_buf, &meta, &compression.encoder_config(false))?;
    let cb = blob.len() as u64;
    Ok(EncodedChunk {
        meta: ColChunkMeta::new(
            field.id(),
            ChunkEncoding::ImiScalar,
            Some(blob_key),
            Some(fw),
            cb,
            raw_bytes,
            nulls,
            None,
            None,
            min_v.map(ScalarValue::Signed),
            max_v.map(ScalarValue::Signed),
            None,
        ),
        blob: Some(blob),
    })
}

pub(super) fn encode_f16_chunk(
    field: &Field,
    bits: &[u16],
    valid: Option<&[u8]>,
    blob_key: u64,
    compression: TableCompression,
    raw_bytes: u64,
) -> TableResult<EncodedChunk> {
    let rows = bits.len();
    let mut nulls = 0u64;
    let mut nans = 0u64;
    let mut min_v: Option<(f32, u16)> = None;
    let mut max_v: Option<(f32, u16)> = None;
    let mut all_same_bits = true;
    let first_bits = bits[0];
    for i in 0..rows {
        if valid.is_some_and(|v| v[i] == 0) {
            nulls += 1;
        } else {
            let b = bits[i];
            if b != first_bits {
                all_same_bits = false;
            }
            let f = f32::from_bits(f16_to_f32_bits(b));
            if f.is_nan() {
                nans += 1;
            } else {
                if min_v.is_none_or(|(m, _)| f < m) {
                    min_v = Some((f, b));
                }
                if max_v.is_none_or(|(m, _)| f > m) {
                    max_v = Some((f, b));
                }
            }
        }
    }
    if nulls == rows as u64 {
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::AllNull,
                None,
                None,
                0,
                raw_bytes,
                nulls,
                Some(0),
                Some(0),
                None,
                None,
                None,
            ),
            blob: None,
        });
    }
    if nulls == 0 && nans == 0 && all_same_bits {
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ConstantInline,
                None,
                None,
                0,
                raw_bytes,
                0,
                Some(0),
                Some(1),
                Some(ScalarValue::F16(first_bits)),
                Some(ScalarValue::F16(first_bits)),
                Some(ScalarValue::F16(first_bits)),
            ),
            blob: None,
        });
    }
    let (fw, fh) = fold_1d(rows, 1024);
    let total = (fw as usize) * (fh as usize);
    let collision = nulls > 0
        && match field.null_policy() {
            NullPolicy::Nan => nans > 0,
            NullPolicy::FloatBits(s) => {
                (0..rows).any(|i| valid.is_none_or(|v| v[i] != 0) && u64::from(bits[i]) == s)
            }
            NullPolicy::MaskPlane => true,
            _ => true,
        };
    if collision {
        let valid_slice = valid.unwrap();
        let mut filled = Vec::with_capacity(rows);
        let mut last_valid = 0u16;
        for i in 0..rows {
            if valid_slice[i] != 0 {
                last_valid = bits[i];
            }
            filled.push(last_valid);
        }
        let mut data_buf = Vec::with_capacity(total * 2);
        pad_repeat_le(&mut data_buf, &filled, total, |v, o| {
            o.extend_from_slice(&v.to_le_bytes())
        });
        let mask_buf = pad_mask(valid_slice, total);
        let blob = encode_planar_masked_imi(
            fw,
            fh,
            SampleType::F16,
            &data_buf,
            &mask_buf,
            field.unit(),
            compression,
        )?;
        let cb = blob.len() as u64;
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ImiPlanarMasked,
                Some(blob_key),
                Some(fw),
                cb,
                raw_bytes,
                nulls,
                Some(nans),
                None,
                min_v.map(|(_, b)| ScalarValue::F16(b)),
                max_v.map(|(_, b)| ScalarValue::F16(b)),
                None,
            ),
            blob: Some(blob),
        });
    }
    let sentinel_bits: u16 = match field.null_policy() {
        NullPolicy::FloatBits(s) => s as u16,
        _ => 0x7E00,
    };
    let mut data_buf = Vec::with_capacity(total * 2);
    let mut last = 0u16;
    for i in 0..rows {
        let v = if valid.is_some_and(|m| m[i] == 0) {
            sentinel_bits
        } else {
            bits[i]
        };
        data_buf.extend_from_slice(&v.to_le_bytes());
        last = v;
    }
    for _ in rows..total {
        data_buf.extend_from_slice(&last.to_le_bytes());
    }
    let info = ImageInfo::new(fw, fh, Channels::Scalar, SampleType::F16);
    let meta = if nulls > 0 || field.unit().is_some() {
        let mut cal = ChannelCalibration::default();
        if let Some(u) = field.unit() {
            cal.unit = Some(u.to_owned());
        }
        if nulls > 0 {
            match field.null_policy() {
                NullPolicy::FloatBits(s) => {
                    cal.float_bits_nodata = Some(FloatBitsNodata::F16(vec![s as u16]));
                }
                _ => cal.nan_is_missing = true,
            }
        }
        build_single_calb_meta(&info, cal)?
    } else {
        Metadata::default()
    };
    let blob = encode_scalar_imi(&info, &data_buf, &meta, &compression.encoder_config(false))?;
    let cb = blob.len() as u64;
    Ok(EncodedChunk {
        meta: ColChunkMeta::new(
            field.id(),
            ChunkEncoding::ImiScalar,
            Some(blob_key),
            Some(fw),
            cb,
            raw_bytes,
            nulls,
            Some(nans),
            None,
            min_v.map(|(_, b)| ScalarValue::F16(b)),
            max_v.map(|(_, b)| ScalarValue::F16(b)),
            None,
        ),
        blob: Some(blob),
    })
}

pub(super) fn encode_f32_chunk(
    field: &Field,
    values: &[f32],
    valid: Option<&[u8]>,
    blob_key: u64,
    compression: TableCompression,
    raw_bytes: u64,
) -> TableResult<EncodedChunk> {
    let rows = values.len();
    let mut nulls = 0u64;
    let mut nans = 0u64;
    let mut min_v: Option<f32> = None;
    let mut max_v: Option<f32> = None;
    let mut all_same_bits = true;
    let first_bits = values[0].to_bits();
    for i in 0..rows {
        if valid.is_some_and(|v| v[i] == 0) {
            nulls += 1;
        } else {
            let v = values[i];
            if v.to_bits() != first_bits {
                all_same_bits = false;
            }
            if v.is_nan() {
                nans += 1;
            } else {
                min_v = Some(min_v.map_or(v, |m| m.min(v)));
                max_v = Some(max_v.map_or(v, |m| m.max(v)));
            }
        }
    }
    if nulls == rows as u64 {
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::AllNull,
                None,
                None,
                0,
                raw_bytes,
                nulls,
                Some(0),
                Some(0),
                None,
                None,
                None,
            ),
            blob: None,
        });
    }
    if nulls == 0 && nans == 0 && all_same_bits {
        let v = f32::from_bits(first_bits);
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ConstantInline,
                None,
                None,
                0,
                raw_bytes,
                0,
                Some(0),
                Some(1),
                Some(ScalarValue::F32(v)),
                Some(ScalarValue::F32(v)),
                Some(ScalarValue::F32(v)),
            ),
            blob: None,
        });
    }

    let (fw, fh) = fold_1d(rows, 1024);
    let total = (fw as usize) * (fh as usize);
    let collision = nulls > 0
        && match field.null_policy() {
            NullPolicy::Nan => nans > 0,
            NullPolicy::FloatBits(s) => (0..rows)
                .any(|i| valid.is_none_or(|v| v[i] != 0) && u64::from(values[i].to_bits()) == s),
            NullPolicy::MaskPlane => true,
            _ => true,
        };
    if collision {
        let valid_slice = valid.unwrap();
        let mut filled = Vec::with_capacity(rows);
        let mut last_valid = 0.0f32;
        for i in 0..rows {
            if valid_slice[i] != 0 {
                last_valid = values[i];
            }
            filled.push(last_valid);
        }
        let mut data_buf = Vec::with_capacity(total * 4);
        pad_repeat_le(&mut data_buf, &filled, total, |v, o| {
            o.extend_from_slice(&v.to_bits().to_le_bytes())
        });
        let mask_buf = pad_mask(valid_slice, total);
        let blob = encode_planar_masked_imi(
            fw,
            fh,
            SampleType::F32,
            &data_buf,
            &mask_buf,
            field.unit(),
            compression,
        )?;
        let cb = blob.len() as u64;
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ImiPlanarMasked,
                Some(blob_key),
                Some(fw),
                cb,
                raw_bytes,
                nulls,
                Some(nans),
                None,
                min_v.map(ScalarValue::F32),
                max_v.map(ScalarValue::F32),
                None,
            ),
            blob: Some(blob),
        });
    }
    let sentinel_bits: u32 = match field.null_policy() {
        NullPolicy::FloatBits(s) => s as u32,
        _ => f32::NAN.to_bits(),
    };
    let mut data_buf = Vec::with_capacity(total * 4);
    let mut last = 0u32;
    for i in 0..rows {
        let b = if valid.is_some_and(|m| m[i] == 0) {
            sentinel_bits
        } else {
            values[i].to_bits()
        };
        data_buf.extend_from_slice(&b.to_le_bytes());
        last = b;
    }
    for _ in rows..total {
        data_buf.extend_from_slice(&last.to_le_bytes());
    }
    let info = ImageInfo::new(fw, fh, Channels::Scalar, SampleType::F32);
    let meta = if nulls > 0 || field.unit().is_some() {
        let mut cal = ChannelCalibration::default();
        if let Some(u) = field.unit() {
            cal.unit = Some(u.to_owned());
        }
        if nulls > 0 {
            match field.null_policy() {
                NullPolicy::FloatBits(s) => {
                    cal.float_bits_nodata = Some(FloatBitsNodata::F32(vec![s as u32]));
                }
                _ => cal.nan_is_missing = true,
            }
        }
        build_single_calb_meta(&info, cal)?
    } else {
        Metadata::default()
    };
    let blob = encode_scalar_imi(&info, &data_buf, &meta, &compression.encoder_config(false))?;
    let cb = blob.len() as u64;
    Ok(EncodedChunk {
        meta: ColChunkMeta::new(
            field.id(),
            ChunkEncoding::ImiScalar,
            Some(blob_key),
            Some(fw),
            cb,
            raw_bytes,
            nulls,
            Some(nans),
            None,
            min_v.map(ScalarValue::F32),
            max_v.map(ScalarValue::F32),
            None,
        ),
        blob: Some(blob),
    })
}

pub(super) fn encode_f64_chunk(
    field: &Field,
    values: &[f64],
    valid: Option<&[u8]>,
    blob_key: u64,
    compression: TableCompression,
    raw_bytes: u64,
) -> TableResult<EncodedChunk> {
    let rows = values.len();
    let mut nulls = 0u64;
    let mut nans = 0u64;
    let mut min_v: Option<f64> = None;
    let mut max_v: Option<f64> = None;
    let mut all_same_bits = true;
    let first_bits = values[0].to_bits();
    for i in 0..rows {
        if valid.is_some_and(|v| v[i] == 0) {
            nulls += 1;
        } else {
            let v = values[i];
            if v.to_bits() != first_bits {
                all_same_bits = false;
            }
            if v.is_nan() {
                nans += 1;
            } else {
                min_v = Some(min_v.map_or(v, |m| m.min(v)));
                max_v = Some(max_v.map_or(v, |m| m.max(v)));
            }
        }
    }
    if nulls == rows as u64 {
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::AllNull,
                None,
                None,
                0,
                raw_bytes,
                nulls,
                Some(0),
                Some(0),
                None,
                None,
                None,
            ),
            blob: None,
        });
    }
    if nulls == 0 && nans == 0 && all_same_bits {
        let v = f64::from_bits(first_bits);
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ConstantInline,
                None,
                None,
                0,
                raw_bytes,
                0,
                Some(0),
                Some(1),
                Some(ScalarValue::F64(v)),
                Some(ScalarValue::F64(v)),
                Some(ScalarValue::F64(v)),
            ),
            blob: None,
        });
    }

    let (fw, fh) = fold_1d(rows, 1024);
    let total = (fw as usize) * (fh as usize);
    let collision = nulls > 0
        && match field.null_policy() {
            NullPolicy::Nan => nans > 0,
            NullPolicy::FloatBits(s) => {
                (0..rows).any(|i| valid.is_none_or(|v| v[i] != 0) && values[i].to_bits() == s)
            }
            NullPolicy::MaskPlane => true,
            _ => true,
        };
    if collision {
        let valid_slice = valid.unwrap();
        let mut filled = Vec::with_capacity(rows);
        let mut last_valid = 0.0f64;
        for i in 0..rows {
            if valid_slice[i] != 0 {
                last_valid = values[i];
            }
            filled.push(last_valid);
        }
        let mut data_buf = Vec::with_capacity(total * 8);
        pad_repeat_le(&mut data_buf, &filled, total, |v, o| {
            o.extend_from_slice(&v.to_bits().to_le_bytes())
        });
        let mask_buf = pad_mask(valid_slice, total);
        let blob = encode_planar_masked_imi(
            fw,
            fh,
            SampleType::F64,
            &data_buf,
            &mask_buf,
            field.unit(),
            compression,
        )?;
        let cb = blob.len() as u64;
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ImiPlanarMasked,
                Some(blob_key),
                Some(fw),
                cb,
                raw_bytes,
                nulls,
                Some(nans),
                None,
                min_v.map(ScalarValue::F64),
                max_v.map(ScalarValue::F64),
                None,
            ),
            blob: Some(blob),
        });
    }
    let sentinel_bits: u64 = match field.null_policy() {
        NullPolicy::FloatBits(s) => s,
        _ => f64::NAN.to_bits(),
    };
    let mut data_buf = Vec::with_capacity(total * 8);
    let mut last = 0u64;
    for i in 0..rows {
        let b = if valid.is_some_and(|m| m[i] == 0) {
            sentinel_bits
        } else {
            values[i].to_bits()
        };
        data_buf.extend_from_slice(&b.to_le_bytes());
        last = b;
    }
    for _ in rows..total {
        data_buf.extend_from_slice(&last.to_le_bytes());
    }
    let info = ImageInfo::new(fw, fh, Channels::Scalar, SampleType::F64);
    let meta = if nulls > 0 || field.unit().is_some() {
        let mut cal = ChannelCalibration::default();
        if let Some(u) = field.unit() {
            cal.unit = Some(u.to_owned());
        }
        if nulls > 0 {
            match field.null_policy() {
                NullPolicy::FloatBits(s) => {
                    cal.float_bits_nodata = Some(FloatBitsNodata::F64(vec![s]));
                }
                _ => cal.nan_is_missing = true,
            }
        }
        build_single_calb_meta(&info, cal)?
    } else {
        Metadata::default()
    };
    let blob = encode_scalar_imi(&info, &data_buf, &meta, &compression.encoder_config(false))?;
    let cb = blob.len() as u64;
    Ok(EncodedChunk {
        meta: ColChunkMeta::new(
            field.id(),
            ChunkEncoding::ImiScalar,
            Some(blob_key),
            Some(fw),
            cb,
            raw_bytes,
            nulls,
            Some(nans),
            None,
            min_v.map(ScalarValue::F64),
            max_v.map(ScalarValue::F64),
            None,
        ),
        blob: Some(blob),
    })
}

pub(super) fn encode_bool_chunk(
    field: &Field,
    values: &[u8],
    valid: Option<&[u8]>,
    blob_key: u64,
    compression: TableCompression,
    raw_bytes: u64,
) -> TableResult<EncodedChunk> {
    let rows = values.len();
    let mut nulls = 0u64;
    let mut has_false = false;
    let mut has_true = false;
    for i in 0..rows {
        if valid.is_some_and(|v| v[i] == 0) {
            nulls += 1;
        } else if values[i] != 0 {
            has_true = true;
        } else {
            has_false = true;
        }
    }
    if nulls == rows as u64 {
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::AllNull,
                None,
                None,
                0,
                raw_bytes,
                nulls,
                None,
                Some(0),
                None,
                None,
                None,
            ),
            blob: None,
        });
    }
    let min_b = !has_false;
    let max_b = has_true;
    if nulls == 0 && min_b == max_b {
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ConstantInline,
                None,
                None,
                0,
                raw_bytes,
                0,
                None,
                Some(1),
                Some(ScalarValue::Bool(min_b)),
                Some(ScalarValue::Bool(max_b)),
                Some(ScalarValue::Bool(min_b)),
            ),
            blob: None,
        });
    }
    let (fw, fh) = fold_1d(rows, 4096);
    let total = (fw as usize) * (fh as usize);
    if nulls == 0 {
        let mut buf = Vec::with_capacity(total);
        for &v in values {
            buf.push(u8::from(v != 0));
        }
        let last = *buf.last().unwrap_or(&0);
        buf.resize(total, last);
        let info = ImageInfo::new(fw, fh, Channels::Scalar, SampleType::U8)
            .with_significant_bits(&[1])
            .map_err(|e| at!(from_imij(e)))?;
        let blob = encode_scalar_imi(
            &info,
            &buf,
            &Metadata::default(),
            &TableCompression::bilevel_config(),
        )?;
        let cb = blob.len() as u64;
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ImiBilevel,
                Some(blob_key),
                Some(fw),
                cb,
                raw_bytes,
                0,
                None,
                Some(2),
                Some(ScalarValue::Bool(false)),
                Some(ScalarValue::Bool(true)),
                None,
            ),
            blob: Some(blob),
        });
    }

    // Nullable bool: MaskPlane if explicitly requested, else single-plane U8 sig_bits=2 (0/1/2).
    if field.null_policy() == NullPolicy::MaskPlane {
        let valid_slice = valid.unwrap();
        let mut val_buf = Vec::with_capacity(total);
        for i in 0..rows {
            val_buf.push(if valid_slice[i] != 0 {
                u8::from(values[i] != 0)
            } else {
                0
            });
        }
        let last = *val_buf.last().unwrap_or(&0);
        val_buf.resize(total, last);
        let mask_buf = pad_mask(valid_slice, total);
        let pinfo = PlanarInfo::new(
            fw,
            fh,
            vec![
                PlaneSpec::new(PlanarRole::Generic(0), SampleType::U8).with_significant_bits(1),
                PlaneSpec::new(PlanarRole::Generic(1), SampleType::U8).with_significant_bits(1),
            ],
        );
        let mut cal0 = ChannelCalibration::default();
        cal0.mask_plane = Some(1);
        let mut rec = ScienceRecords::default();
        rec.calibration = vec![cal0, ChannelCalibration::default()];
        let mut meta = Metadata::default();
        rec.write_planar_metadata(&pinfo, &mut meta)
            .map_err(|e| at!(from_imij(e)))?;
        let slices = [
            PlaneSlice::packed(&val_buf, fw as usize),
            PlaneSlice::packed(&mask_buf, fw as usize),
        ];
        let cfgs = [
            TableCompression::bilevel_config(),
            TableCompression::bilevel_config(),
        ];
        let blob = encode_planar_with_configs(
            &pinfo,
            &slices,
            &meta,
            &cfgs,
            imij::v4::DirectoryPlacement::None,
            false,
        )
        .map_err(from_imij_at)?;
        let cb = blob.len() as u64;
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ImiPlanarMasked,
                Some(blob_key),
                Some(fw),
                cb,
                raw_bytes,
                nulls,
                None,
                None,
                Some(ScalarValue::Bool(min_b)),
                Some(ScalarValue::Bool(max_b)),
                None,
            ),
            blob: Some(blob),
        });
    }

    let valid_slice = valid.unwrap();
    let mut buf = Vec::with_capacity(total);
    for i in 0..rows {
        buf.push(if valid_slice[i] == 0 {
            2
        } else {
            u8::from(values[i] != 0)
        });
    }
    let last = *buf.last().unwrap_or(&2);
    buf.resize(total, last);
    let info = ImageInfo::new(fw, fh, Channels::Scalar, SampleType::U8)
        .with_significant_bits(&[2])
        .map_err(|e| at!(from_imij(e)))?;
    let mut cal = ChannelCalibration::default();
    cal.integer_nodata = Some(IntegerNodata::Unsigned(vec![2]));
    let meta = build_single_calb_meta(&info, cal)?;
    let blob = encode_scalar_imi(&info, &buf, &meta, &compression.encoder_config(false))?;
    let cb = blob.len() as u64;
    Ok(EncodedChunk {
        meta: ColChunkMeta::new(
            field.id(),
            ChunkEncoding::ImiScalar,
            Some(blob_key),
            Some(fw),
            cb,
            raw_bytes,
            nulls,
            None,
            None,
            Some(ScalarValue::Bool(min_b)),
            Some(ScalarValue::Bool(max_b)),
            None,
        ),
        blob: Some(blob),
    })
}
