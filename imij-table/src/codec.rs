//! Physical V4 `.imi` column-chunk encoder & decoder for all 8 `imi.tabular.v1`
//! encodings (`AllNull`, `ConstantInline`, `ImiScalar`, `ImiBilevel`, `ImiCatgDict`,
//! `ImiPlanarVarByte`, `ImiPlanarMasked`, `ImiPlanarDec128`).

use std::collections::HashMap;

use imij::decode_resources::{DecodePolicy, DecodeSession};
use imij::science::{Category, ChannelCalibration, FloatBitsNodata, IntegerNodata, ScienceRecords};
use imij::v4::FastLzPreset;
use imij::{
    Channels, DecodeSpeed, ImageInfo, ImageRef, ImiEncoderConfig, LosslessTuning, Metadata,
    MetadataLimits, PlanarInfo, PlanarRole, PlaneSlice, PlaneSpec, SampleType,
    decode_planar_with_session, encode_planar_with_configs,
};
use whereat::at;

use crate::batch::{ColumnData, Validity};
use crate::error::{TableError, TableResult, from_imij};
use crate::manifest::{ChunkEncoding, ColChunkMeta, ScalarValue, f16_to_f32_bits};
use crate::schema::{ColumnType, DictIndex, Field, NullPolicy};

/// Compression speed / ratio preset for `imij-table` writers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TableCompression {
    /// Fastest encode & decode (`MinLZ` SuperFast via `Feature::FastLz`).
    Instant,
    /// Fast encode & multi-GB/s decode (`misa77` CompactFast via `Feature::FastLz`).
    Fast,
    /// Balanced speed & strong compression (`Zstd-3` / V4 lossless).
    #[default]
    Balanced,
    /// Maximum archival compression (`Zstd-15` + `Feature::ZstdDict` / V4 Compact).
    Compact,
}

impl TableCompression {
    pub(crate) fn encoder_config(self, raw_bytes_only: bool) -> ImiEncoderConfig {
        let mut tuning = LosslessTuning::default().with_raw_bytes_only(raw_bytes_only);
        match self {
            Self::Instant => {
                tuning = tuning.with_fast_lz(Some(FastLzPreset::MinlzSuperFast));
                ImiEncoderConfig::lossless()
                    .with_threads(1)
                    .with_lossless_tuning(tuning)
            }
            Self::Fast => {
                tuning = tuning.with_fast_lz(Some(FastLzPreset::CompactFast));
                ImiEncoderConfig::lossless()
                    .with_threads(1)
                    .with_lossless_tuning(tuning)
            }
            Self::Balanced => ImiEncoderConfig::lossless()
                .with_threads(1)
                .with_decode_speed(DecodeSpeed::Fastest)
                .with_effort(2.0)
                .with_lossless_tuning(tuning),
            Self::Compact => ImiEncoderConfig::lossless()
                .with_threads(1)
                .with_decode_speed(DecodeSpeed::Balanced)
                .with_effort(8.0)
                .with_lossless_tuning(tuning),
        }
    }

    pub(crate) fn bilevel_config() -> ImiEncoderConfig {
        ImiEncoderConfig::lossless()
            .with_threads(1)
            .with_decode_speed(DecodeSpeed::Fastest)
            .with_effort(2.0)
    }
}

/// Result of encoding one column chunk inside a row group.
pub(crate) struct EncodedChunk {
    pub meta: ColChunkMeta,
    pub blob: Option<Vec<u8>>,
}

/// Encode a single column slice for one row group into a standard standalone V4
/// `.imi` blob (or zero bytes for `AllNull` / `ConstantInline`).
pub(crate) fn encode_column_chunk(
    field: &Field,
    col: &ColumnData,
    blob_key: u64,
    compression: TableCompression,
) -> TableResult<EncodedChunk> {
    let rows = col.len();
    if rows == 0 {
        return Err(at!(TableError::InvalidInput(
            "cannot encode 0-row column chunk".into()
        )));
    }
    let raw_bytes = col.raw_bytes();

    match col {
        ColumnData::U8 { values, valid } => encode_unsigned_chunk(
            field,
            values,
            valid.as_deref(),
            SampleType::U8,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::U16 { values, valid } => encode_unsigned_chunk(
            field,
            values,
            valid.as_deref(),
            SampleType::U16,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::U32 { values, valid } => encode_unsigned_chunk(
            field,
            values,
            valid.as_deref(),
            SampleType::U32,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::U64 { values, valid } => encode_unsigned_chunk(
            field,
            values,
            valid.as_deref(),
            SampleType::U64,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::I8 { values, valid } => encode_signed_chunk(
            field,
            values,
            valid.as_deref(),
            SampleType::I8,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::I16 { values, valid } => encode_signed_chunk(
            field,
            values,
            valid.as_deref(),
            SampleType::I16,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::I32 { values, valid } => encode_signed_chunk(
            field,
            values,
            valid.as_deref(),
            SampleType::I32,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::I64 { values, valid } => encode_signed_chunk(
            field,
            values,
            valid.as_deref(),
            SampleType::I64,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::F16 { bits, valid } => encode_f16_chunk(
            field,
            bits,
            valid.as_deref(),
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::F32 { values, valid } => encode_f32_chunk(
            field,
            values,
            valid.as_deref(),
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::F64 { values, valid } => encode_f64_chunk(
            field,
            values,
            valid.as_deref(),
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::Bool { values, valid } => encode_bool_chunk(
            field,
            values,
            valid.as_deref(),
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::Utf8 {
            offsets,
            data,
            valid,
        } => encode_varbyte_or_dict_chunk(
            field,
            rows,
            |i| {
                if valid.as_ref().is_some_and(|v| v[i] == 0) {
                    None
                } else {
                    Some(&data[offsets[i] as usize..offsets[i + 1] as usize])
                }
            },
            false,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::Binary {
            offsets,
            data,
            valid,
        } => encode_varbyte_or_dict_chunk(
            field,
            rows,
            |i| {
                if valid.as_ref().is_some_and(|v| v[i] == 0) {
                    None
                } else {
                    Some(&data[offsets[i] as usize..offsets[i + 1] as usize])
                }
            },
            true,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::DictUtf8 {
            codes,
            dict,
            nullable,
        } => encode_varbyte_or_dict_chunk(
            field,
            rows,
            |i| {
                let c = codes[i];
                if c == 0 && *nullable {
                    None
                } else if c == 0 {
                    dict.first().map(|s| s.as_bytes())
                } else {
                    dict.get((c - 1) as usize).map(|s| s.as_bytes())
                }
            },
            false,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::DictBinary {
            codes,
            dict,
            nullable,
        } => encode_varbyte_or_dict_chunk(
            field,
            rows,
            |i| {
                let c = codes[i];
                if c == 0 && *nullable {
                    None
                } else if c == 0 {
                    dict.first().map(Vec::as_slice)
                } else {
                    dict.get((c - 1) as usize).map(Vec::as_slice)
                }
            },
            true,
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::Decimal128 { values, valid } => encode_dec128_chunk(
            field,
            values,
            valid.as_deref(),
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::FixedBinary { len, data, valid } => encode_fixed_chunk(
            field,
            rows,
            SampleType::U8,
            *len as usize,
            data,
            valid.as_deref(),
            blob_key,
            compression,
            raw_bytes,
        ),
        ColumnData::FixedSizeList {
            item,
            len,
            data,
            valid,
        } => encode_fixed_chunk(
            field,
            rows,
            item.sample_type(),
            *len as usize,
            data,
            valid.as_deref(),
            blob_key,
            compression,
            raw_bytes,
        ),
    }
}

fn fold_1d(rows: usize, max_w: usize) -> (u32, u32) {
    let fw = max_w.min(rows.max(1));
    let fh = rows.div_ceil(fw);
    (fw as u32, fh as u32)
}

fn encode_scalar_imi(
    info: &ImageInfo,
    pixels: &[u8],
    meta: &Metadata,
    cfg: &ImiEncoderConfig,
) -> TableResult<Vec<u8>> {
    cfg.encode_samples(ImageRef::packed(pixels, info), meta)
        .map_err(|e| at!(from_imij(e)))
}

fn build_single_calb_meta(info: &ImageInfo, cal: ChannelCalibration) -> TableResult<Metadata> {
    let mut meta = Metadata::default();
    let mut rec = ScienceRecords::default();
    rec.calibration.push(cal);
    rec.write_metadata(info, &mut meta)
        .map_err(|e| at!(from_imij(e)))?;
    Ok(meta)
}

fn encode_planar_masked_imi(
    width: u32,
    height: u32,
    sample: SampleType,
    data_plane: &[u8],
    mask_plane: &[u8],
    unit: Option<&str>,
    compression: TableCompression,
) -> TableResult<Vec<u8>> {
    let pinfo = PlanarInfo::new(
        width,
        height,
        vec![
            PlaneSpec::new(PlanarRole::Generic(0), sample),
            PlaneSpec::new(PlanarRole::Generic(1), SampleType::U8).with_significant_bits(1),
        ],
    );
    let mut cal0 = ChannelCalibration::default();
    cal0.mask_plane = Some(1);
    if let Some(u) = unit {
        cal0.unit = Some(u.to_owned());
    }
    let mut rec = ScienceRecords::default();
    rec.calibration = vec![cal0, ChannelCalibration::default()];
    let mut meta = Metadata::default();
    rec.write_planar_metadata(&pinfo, &mut meta)
        .map_err(|e| at!(from_imij(e)))?;

    let slices = [
        PlaneSlice::packed(data_plane, pinfo.plane_row_bytes(0).unwrap()),
        PlaneSlice::packed(mask_plane, pinfo.plane_row_bytes(1).unwrap()),
    ];
    let cfgs = [
        compression.encoder_config(false),
        TableCompression::bilevel_config(),
    ];
    encode_planar_with_configs(
        &pinfo,
        &slices,
        &meta,
        &cfgs,
        imij::v4::DirectoryPlacement::None,
        false,
    )
    .map_err(|e| at!(from_imij(e)))
}

fn pad_repeat_le<T: Copy>(
    out: &mut Vec<u8>,
    values: &[T],
    total_elems: usize,
    to_le: impl Fn(T, &mut Vec<u8>),
) {
    for &v in values {
        to_le(v, out);
    }
    if let Some(&last) = values.last() {
        for _ in values.len()..total_elems {
            to_le(last, out);
        }
    }
}

fn pad_mask(valid: &[u8], total_elems: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(total_elems);
    out.extend(valid.iter().map(|&v| u8::from(v != 0)));
    let last = *out.last().unwrap_or(&0);
    out.resize(total_elems, last);
    out
}

trait UnsignedPrim: Copy + Ord + Into<u64> {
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

fn encode_unsigned_chunk<T: UnsignedPrim>(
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

trait SignedPrim: Copy + Ord + Into<i64> {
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

fn encode_signed_chunk<T: SignedPrim>(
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

fn encode_f16_chunk(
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

fn encode_f32_chunk(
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

fn encode_f64_chunk(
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

fn encode_bool_chunk(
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
        let mut info = ImageInfo::new(fw, fh, Channels::Scalar, SampleType::U8);
        info.significant_bits[0] = 1;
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
        .map_err(|e| at!(from_imij(e)))?;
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
    let mut info = ImageInfo::new(fw, fh, Channels::Scalar, SampleType::U8);
    info.significant_bits[0] = 2;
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

fn encode_varbyte_or_dict_chunk<'a>(
    field: &Field,
    rows: usize,
    get_row: impl Fn(usize) -> Option<&'a [u8]>,
    is_binary: bool,
    blob_key: u64,
    compression: TableCompression,
    raw_bytes: u64,
) -> TableResult<EncodedChunk> {
    let mut nulls = 0u64;
    let mut total_payload_bytes: u64 = 0;
    let mut min_b: Option<&'a [u8]> = None;
    let mut max_b: Option<&'a [u8]> = None;
    let mut first_val: Option<&'a [u8]> = None;
    let mut all_same = true;

    let force_dict = matches!(field.col_type(), ColumnType::Dictionary { .. });
    let dict_cap = if force_dict {
        u32::MAX as usize - 1
    } else {
        65_536usize.min((rows / 4).max(16))
    };
    let mut dict_map: HashMap<&'a [u8], u32> = HashMap::new();
    let mut dict_vals: Vec<&'a [u8]> = Vec::new();
    let mut dict_aborted = false;
    let mut dict_bytes = 0usize;

    for i in 0..rows {
        if let Some(bytes) = get_row(i) {
            total_payload_bytes += bytes.len() as u64;
            if let Some(fv) = first_val {
                if fv != bytes {
                    all_same = false;
                }
            } else {
                first_val = Some(bytes);
            }
            if min_b.is_none_or(|m| bytes < m) {
                min_b = Some(bytes);
            }
            if max_b.is_none_or(|m| bytes > m) {
                max_b = Some(bytes);
            }
            if !dict_aborted && !dict_map.contains_key(bytes) {
                if dict_vals.len() >= dict_cap {
                    dict_aborted = true;
                } else {
                    let code = (dict_vals.len() + 1) as u32;
                    dict_map.insert(bytes, code);
                    dict_vals.push(bytes);
                    dict_bytes += bytes.len() + 4;
                }
            }
        } else {
            nulls += 1;
            all_same = false;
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

    let make_bound = |b: &[u8]| {
        if is_binary {
            ScalarValue::Bytes(b.to_vec())
        } else {
            ScalarValue::Utf8(String::from_utf8_lossy(b).into_owned())
        }
    };

    if nulls == 0
        && all_same
        && let Some(fv) = first_val
        && fv.len() <= 256
    {
        let sv = if is_binary {
            ScalarValue::Bytes(fv.to_vec())
        } else {
            ScalarValue::Utf8(
                std::str::from_utf8(fv)
                    .map_err(|_| at!(TableError::InvalidInput("invalid UTF-8".into())))?
                    .to_owned(),
            )
        };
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
                Some(sv.clone()),
                Some(sv.clone()),
                Some(sv),
            ),
            blob: None,
        });
    }

    // Decide ImiCatgDict vs ImiPlanarVarByte.
    let est_code_bytes = if dict_vals.len() < 255 {
        rows
    } else if dict_vals.len() < 65_535 {
        rows * 2
    } else {
        rows * 4
    };
    let use_dict = !dict_aborted
        && (force_dict
            || (est_code_bytes + dict_bytes) < (total_payload_bytes as usize + rows * 2));

    if use_dict {
        let sample = match field.col_type() {
            ColumnType::Dictionary { index, .. } => {
                let s = index.sample_type();
                let max_code = match index {
                    DictIndex::U8 => 255usize,
                    DictIndex::U16 => 65_535usize,
                    DictIndex::U32 => u32::MAX as usize - 1,
                };
                if dict_vals.len() <= max_code {
                    s
                } else if dict_vals.len() <= 65_535 {
                    SampleType::U16
                } else {
                    SampleType::U32
                }
            }
            _ => {
                if dict_vals.len() <= 255 {
                    SampleType::U8
                } else if dict_vals.len() <= 65_535 {
                    SampleType::U16
                } else {
                    SampleType::U32
                }
            }
        };
        let (fw, fh) = fold_1d(rows, 1024);
        let total = (fw as usize) * (fh as usize);
        let mut code_buf = Vec::with_capacity(total * sample.bytes());
        let mut last_code = 0u32;
        for i in 0..rows {
            let code = match get_row(i) {
                None => 0u32,
                Some(b) => *dict_map.get(b).unwrap(),
            };
            match sample {
                SampleType::U8 => code_buf.push(code as u8),
                SampleType::U16 => code_buf.extend_from_slice(&(code as u16).to_le_bytes()),
                _ => code_buf.extend_from_slice(&code.to_le_bytes()),
            }
            last_code = code;
        }
        for _ in rows..total {
            match sample {
                SampleType::U8 => code_buf.push(last_code as u8),
                SampleType::U16 => code_buf.extend_from_slice(&(last_code as u16).to_le_bytes()),
                _ => code_buf.extend_from_slice(&last_code.to_le_bytes()),
            }
        }
        let info = ImageInfo::new(fw, fh, Channels::Scalar, sample);
        let mut rec = ScienceRecords::default();
        if nulls > 0 || field.is_nullable() {
            let mut cal = ChannelCalibration::default();
            cal.integer_nodata = Some(IntegerNodata::Unsigned(vec![0]));
            rec.calibration.push(cal);
        }
        let mut cats = Vec::with_capacity(dict_vals.len());
        for (idx, bytes) in dict_vals.iter().enumerate() {
            let key = (idx + 1) as u64;
            let cat = if is_binary {
                Category::new_unsigned(key).with_raw_name(bytes.to_vec())
            } else {
                let s = std::str::from_utf8(bytes)
                    .map_err(|_| at!(TableError::InvalidInput("invalid UTF-8 in dict".into())))?;
                Category::new_unsigned(key).with_name(s)
            };
            cats.push(cat);
        }
        rec.categories.push(cats);
        let mut meta = Metadata::default();
        rec.write_metadata(&info, &mut meta)
            .map_err(|e| at!(from_imij(e)))?;
        let blob = encode_scalar_imi(&info, &code_buf, &meta, &compression.encoder_config(false))?;
        let cb = blob.len() as u64;
        return Ok(EncodedChunk {
            meta: ColChunkMeta::new(
                field.id(),
                ChunkEncoding::ImiCatgDict,
                Some(blob_key),
                Some(fw),
                cb,
                raw_bytes,
                nulls,
                None,
                Some(dict_vals.len() as u64),
                min_b.map(make_bound),
                max_b.map(make_bound),
                None,
            ),
            blob: Some(blob),
        });
    }

    // ImiPlanarVarByte: 2-plane Feature::Planar [Plane 0: U32/U64 lengths, Plane 1: U8 raw bytes]
    let use_u64_len = total_payload_bytes >= u64::from(u32::MAX);
    let len_sample = if use_u64_len {
        SampleType::U64
    } else {
        SampleType::U32
    };
    let total_bytes_usize = usize::try_from(total_payload_bytes)
        .map_err(|_| at!(TableError::TooLarge("varbyte plane exceeds usize".into())))?;

    let (canvas_w, canvas_h, p0_hx, p0_vy, p1_hx, p1_vy) =
        varbyte_planar_geometry(rows, total_bytes_usize);
    let pinfo = PlanarInfo::new(
        canvas_w,
        canvas_h,
        vec![
            PlaneSpec::new(PlanarRole::Generic(0), len_sample).with_subsampling(p0_hx, p0_vy),
            PlaneSpec::new(PlanarRole::Generic(1), SampleType::U8).with_subsampling(p1_hx, p1_vy),
        ],
    );
    let (p0_w, p0_h) = pinfo.plane_dimensions(0).unwrap();
    let (p1_w, p1_h) = pinfo.plane_dimensions(1).unwrap();
    let p0_elems = (p0_w as usize) * (p0_h as usize);
    let p1_elems = (p1_w as usize) * (p1_h as usize);

    let mut len_buf = Vec::with_capacity(p0_elems * len_sample.bytes());
    let mut byte_buf = Vec::with_capacity(p1_elems);
    let mut last_len = 0u64;
    for i in 0..rows {
        let l = match get_row(i) {
            None => {
                if use_u64_len {
                    u64::MAX
                } else {
                    u64::from(u32::MAX)
                }
            }
            Some(b) => {
                byte_buf.extend_from_slice(b);
                b.len() as u64
            }
        };
        if use_u64_len {
            len_buf.extend_from_slice(&l.to_le_bytes());
        } else {
            len_buf.extend_from_slice(&(l as u32).to_le_bytes());
        }
        last_len = l;
    }
    for _ in rows..p0_elems {
        if use_u64_len {
            len_buf.extend_from_slice(&last_len.to_le_bytes());
        } else {
            len_buf.extend_from_slice(&(last_len as u32).to_le_bytes());
        }
    }
    byte_buf.resize(p1_elems, 0);

    let mut meta = Metadata::default();
    if nulls > 0 || field.is_nullable() {
        let mut cal0 = ChannelCalibration::default();
        cal0.integer_nodata = Some(IntegerNodata::Unsigned(vec![if use_u64_len {
            u64::MAX
        } else {
            u64::from(u32::MAX)
        }]));
        let mut rec = ScienceRecords::default();
        rec.calibration = vec![cal0, ChannelCalibration::default()];
        rec.write_planar_metadata(&pinfo, &mut meta)
            .map_err(|e| at!(from_imij(e)))?;
    }

    let slices = [
        PlaneSlice::packed(&len_buf, pinfo.plane_row_bytes(0).unwrap()),
        PlaneSlice::packed(&byte_buf, pinfo.plane_row_bytes(1).unwrap()),
    ];
    let cfgs = [
        compression.encoder_config(false),
        // Plane 1 raw UTF-8/binary stream: skip 2D spatial pixel predictors (`G6`)!
        compression.encoder_config(true),
    ];
    let blob = encode_planar_with_configs(
        &pinfo,
        &slices,
        &meta,
        &cfgs,
        imij::v4::DirectoryPlacement::None,
        false,
    )
    .map_err(|e| at!(from_imij(e)))?;
    let cb = blob.len() as u64;
    Ok(EncodedChunk {
        meta: ColChunkMeta::new(
            field.id(),
            ChunkEncoding::ImiPlanarVarByte,
            Some(blob_key),
            Some(p0_w),
            cb,
            raw_bytes,
            nulls,
            None,
            None,
            min_b.map(make_bound),
            max_b.map(make_bound),
            None,
        ),
        blob: Some(blob),
    })
}

/// Compute valid `Feature::Planar` canvas `(W, H)` and subsampling factors
/// `(p0_hx, p0_vy, p1_hx, p1_vy)` with at least one `(1, 1)` anchor plane such
/// that `pw0 * ph0 >= rows` and `pw1 * ph1 >= total_bytes.max(1)`.
fn varbyte_planar_geometry(rows: usize, total_bytes: usize) -> (u32, u32, u8, u8, u8, u8) {
    let tb = total_bytes.max(1);
    if tb >= rows {
        let w = 4096usize.min(tb);
        let h = tb.div_ceil(w);
        // Plane 1 is the (1, 1) anchor. Subsample Plane 0 as tightly as possible
        // while keeping ceil(w / hx) * ceil(h / vy) >= rows.
        let mut hx = (w / 1024).clamp(1, 255);
        while hx > 1 && w.div_ceil(hx) * h < rows {
            hx -= 1;
        }
        let pw0 = w.div_ceil(hx);
        let target_ph0 = rows.div_ceil(pw0).max(1);
        let mut vy = (h / target_ph0).clamp(1, 255);
        while vy > 1 && pw0 * h.div_ceil(vy) < rows {
            vy -= 1;
        }
        (w as u32, h as u32, hx as u8, vy as u8, 1, 1)
    } else {
        let w = 1024usize.min(rows.max(1));
        let h = rows.div_ceil(w);
        // Plane 0 is the (1, 1) anchor. Subsample Plane 1 tightly while keeping
        // ceil(w / hx) * ceil(h / vy) >= tb.
        let mut vy = (h / tb.div_ceil(w).max(1)).clamp(1, 255);
        while vy > 1 && w * h.div_ceil(vy) < tb {
            vy -= 1;
        }
        let ph1 = h.div_ceil(vy);
        let target_pw1 = tb.div_ceil(ph1).max(1);
        let mut hx = (w / target_pw1).clamp(1, 255);
        while hx > 1 && w.div_ceil(hx) * ph1 < tb {
            hx -= 1;
        }
        (w as u32, h as u32, 1, 1, hx as u8, vy as u8)
    }
}

fn encode_dec128_chunk(
    field: &Field,
    values: &[i128],
    valid: Option<&[u8]>,
    blob_key: u64,
    compression: TableCompression,
    raw_bytes: u64,
) -> TableResult<EncodedChunk> {
    let rows = values.len();
    let mut nulls = 0u64;
    let mut min_v: Option<i128> = None;
    let mut max_v: Option<i128> = None;
    for i in 0..rows {
        if valid.is_some_and(|v| v[i] == 0) {
            nulls += 1;
        } else {
            let v = values[i];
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
                Some(ScalarValue::Dec128(v)),
                Some(ScalarValue::Dec128(v)),
                Some(ScalarValue::Dec128(v)),
            ),
            blob: None,
        });
    }
    let (fw, fh) = fold_1d(rows, 1024);
    let total = (fw as usize) * (fh as usize);
    let mut lo_buf = Vec::with_capacity(total * 8);
    let mut hi_buf = Vec::with_capacity(total * 8);
    let mut last = min_v.unwrap_or(0);
    for i in 0..rows {
        let v = if valid.is_some_and(|m| m[i] == 0) {
            last
        } else {
            last = values[i];
            last
        };
        let lo = v as u64;
        let hi = (v >> 64) as i64;
        lo_buf.extend_from_slice(&lo.to_le_bytes());
        hi_buf.extend_from_slice(&hi.to_le_bytes());
    }
    for _ in rows..total {
        lo_buf.extend_from_slice(&(last as u64).to_le_bytes());
        hi_buf.extend_from_slice(&((last >> 64) as i64).to_le_bytes());
    }

    let blob = if nulls > 0 {
        let mask_buf = pad_mask(valid.unwrap(), total);
        let pinfo = PlanarInfo::new(
            fw,
            fh,
            vec![
                PlaneSpec::new(PlanarRole::Generic(0), SampleType::U64),
                PlaneSpec::new(PlanarRole::Generic(1), SampleType::I64),
                PlaneSpec::new(PlanarRole::Generic(2), SampleType::U8).with_significant_bits(1),
            ],
        );
        let mut cal0 = ChannelCalibration::default();
        cal0.mask_plane = Some(2);
        let mut cal1 = ChannelCalibration::default();
        cal1.mask_plane = Some(2);
        let mut rec = ScienceRecords::default();
        rec.calibration = vec![cal0, cal1, ChannelCalibration::default()];
        let mut meta = Metadata::default();
        rec.write_planar_metadata(&pinfo, &mut meta)
            .map_err(|e| at!(from_imij(e)))?;
        let slices = [
            PlaneSlice::packed(&lo_buf, pinfo.plane_row_bytes(0).unwrap()),
            PlaneSlice::packed(&hi_buf, pinfo.plane_row_bytes(1).unwrap()),
            PlaneSlice::packed(&mask_buf, pinfo.plane_row_bytes(2).unwrap()),
        ];
        let cfgs = [
            compression.encoder_config(false),
            compression.encoder_config(false),
            TableCompression::bilevel_config(),
        ];
        encode_planar_with_configs(
            &pinfo,
            &slices,
            &meta,
            &cfgs,
            imij::v4::DirectoryPlacement::None,
            false,
        )
        .map_err(|e| at!(from_imij(e)))?
    } else {
        let pinfo = PlanarInfo::new(
            fw,
            fh,
            vec![
                PlaneSpec::new(PlanarRole::Generic(0), SampleType::U64),
                PlaneSpec::new(PlanarRole::Generic(1), SampleType::I64),
            ],
        );
        let slices = [
            PlaneSlice::packed(&lo_buf, pinfo.plane_row_bytes(0).unwrap()),
            PlaneSlice::packed(&hi_buf, pinfo.plane_row_bytes(1).unwrap()),
        ];
        let cfgs = [
            compression.encoder_config(false),
            compression.encoder_config(false),
        ];
        encode_planar_with_configs(
            &pinfo,
            &slices,
            &Metadata::default(),
            &cfgs,
            imij::v4::DirectoryPlacement::None,
            false,
        )
        .map_err(|e| at!(from_imij(e)))?
    };
    let cb = blob.len() as u64;
    Ok(EncodedChunk {
        meta: ColChunkMeta::new(
            field.id(),
            ChunkEncoding::ImiPlanarDec128,
            Some(blob_key),
            Some(fw),
            cb,
            raw_bytes,
            nulls,
            None,
            None,
            min_v.map(ScalarValue::Dec128),
            max_v.map(ScalarValue::Dec128),
            None,
        ),
        blob: Some(blob),
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_fixed_chunk(
    field: &Field,
    rows: usize,
    sample: SampleType,
    elems_per_row: usize,
    data: &[u8],
    valid: Option<&[u8]>,
    blob_key: u64,
    compression: TableCompression,
    raw_bytes: u64,
) -> TableResult<EncodedChunk> {
    let row_bytes = elems_per_row * sample.bytes();
    let nulls = valid.map_or(0u64, |v| v.iter().filter(|&&b| b == 0).count() as u64);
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
    let fw = elems_per_row as u32;
    let fh = rows as u32;
    let is_fixed_bin = matches!(
        field.col_type(),
        ColumnType::Uuid | ColumnType::FixedBinary { .. }
    );
    let mut min_b: Option<&[u8]> = None;
    let mut max_b: Option<&[u8]> = None;
    if is_fixed_bin {
        for i in 0..rows {
            if valid.is_none_or(|v| v[i] != 0) {
                let slice = &data[i * row_bytes..(i + 1) * row_bytes];
                if min_b.is_none_or(|m| slice < m) {
                    min_b = Some(slice);
                }
                if max_b.is_none_or(|m| slice > m) {
                    max_b = Some(slice);
                }
            }
        }
    }
    if nulls > 0 {
        let valid_slice = valid.unwrap();
        // Forward-fill last valid element into null slots for smooth compression.
        let mut filled = vec![0u8; rows * row_bytes];
        let mut last_valid_idx: Option<usize> = None;
        for i in 0..rows {
            if valid_slice[i] != 0 {
                filled[i * row_bytes..(i + 1) * row_bytes]
                    .copy_from_slice(&data[i * row_bytes..(i + 1) * row_bytes]);
                last_valid_idx = Some(i);
            } else if let Some(prev) = last_valid_idx {
                filled[i * row_bytes..(i + 1) * row_bytes]
                    .copy_from_slice(&data[prev * row_bytes..(prev + 1) * row_bytes]);
            }
        }
        // Mask plane has 1 bit per row; subsample horizontally by `elems_per_row`
        // if <= 255, otherwise broadcast per-row validity across the mask plane
        // (Bilevel compresses horizontal-run rows to ~1 bit/row).
        let (hx_mask, mask_buf) = if elems_per_row <= 255 {
            (
                elems_per_row as u8,
                valid_slice
                    .iter()
                    .map(|&v| u8::from(v != 0))
                    .collect::<Vec<u8>>(),
            )
        } else {
            let mut m = Vec::with_capacity(rows * elems_per_row);
            for &v in valid_slice {
                let bit = u8::from(v != 0);
                m.extend(std::iter::repeat_n(bit, elems_per_row));
            }
            (1u8, m)
        };
        let pinfo = PlanarInfo::new(
            fw,
            fh,
            vec![
                PlaneSpec::new(PlanarRole::Generic(0), sample),
                PlaneSpec::new(PlanarRole::Generic(1), SampleType::U8)
                    .with_significant_bits(1)
                    .with_subsampling(hx_mask, 1),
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
            PlaneSlice::packed(&filled, pinfo.plane_row_bytes(0).unwrap()),
            PlaneSlice::packed(&mask_buf, pinfo.plane_row_bytes(1).unwrap()),
        ];
        let cfgs = [
            compression.encoder_config(false),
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
        .map_err(|e| at!(from_imij(e)))?;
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
                min_b.map(|b| ScalarValue::Bytes(b.to_vec())),
                max_b.map(|b| ScalarValue::Bytes(b.to_vec())),
                None,
            ),
            blob: Some(blob),
        });
    }

    let info = ImageInfo::new(fw, fh, Channels::Scalar, sample);
    let blob = encode_scalar_imi(
        &info,
        data,
        &Metadata::default(),
        &compression.encoder_config(false),
    )?;
    let cb = blob.len() as u64;
    Ok(EncodedChunk {
        meta: ColChunkMeta::new(
            field.id(),
            ChunkEncoding::ImiScalar,
            Some(blob_key),
            Some(fw),
            cb,
            raw_bytes,
            0,
            None,
            None,
            min_b.map(|b| ScalarValue::Bytes(b.to_vec())),
            max_b.map(|b| ScalarValue::Bytes(b.to_vec())),
            None,
        ),
        blob: Some(blob),
    })
}

// ============================================================================
// DECODING
// ============================================================================

/// Decode one physical column chunk back into [`ColumnData`] of length `rows`.
pub(crate) fn decode_column_chunk(
    field: &Field,
    meta: &ColChunkMeta,
    rows: usize,
    blob: Option<&[u8]>,
    metadata_limits: MetadataLimits,
) -> TableResult<ColumnData> {
    match meta.encoding() {
        ChunkEncoding::AllNull => Ok(make_all_null_column(field.col_type(), rows)),
        ChunkEncoding::ConstantInline => {
            let val = meta
                .inline_val()
                .ok_or_else(|| at!(TableError::Corrupt("ConstantInline missing val".into())))?;
            make_constant_column(field.col_type(), val, rows)
        }
        ChunkEncoding::ImiScalar => {
            let bytes =
                blob.ok_or_else(|| at!(TableError::Corrupt("missing scalar blob".into())))?;
            decode_scalar_chunk(field, rows, bytes, metadata_limits)
        }
        ChunkEncoding::ImiBilevel => {
            let bytes =
                blob.ok_or_else(|| at!(TableError::Corrupt("missing bilevel blob".into())))?;
            let (info, px, _) = decode_imi_with_meta(bytes, metadata_limits)?;
            if info.sample != SampleType::U8 || px.len() < rows {
                return Err(at!(TableError::Corrupt("invalid bilevel chunk".into())));
            }
            Ok(ColumnData::Bool {
                values: px[..rows].to_vec(),
                valid: None,
            })
        }
        ChunkEncoding::ImiCatgDict => {
            let bytes = blob.ok_or_else(|| at!(TableError::Corrupt("missing dict blob".into())))?;
            decode_catg_dict_chunk(field, rows, bytes, metadata_limits)
        }
        ChunkEncoding::ImiPlanarVarByte => {
            let bytes =
                blob.ok_or_else(|| at!(TableError::Corrupt("missing varbyte blob".into())))?;
            decode_varbyte_chunk(field, rows, bytes, metadata_limits)
        }
        ChunkEncoding::ImiPlanarMasked => {
            let bytes =
                blob.ok_or_else(|| at!(TableError::Corrupt("missing masked blob".into())))?;
            decode_masked_chunk(field, rows, bytes, metadata_limits)
        }
        ChunkEncoding::ImiPlanarDec128 => {
            let bytes =
                blob.ok_or_else(|| at!(TableError::Corrupt("missing dec128 blob".into())))?;
            decode_dec128_chunk(rows, bytes, metadata_limits)
        }
    }
}

fn make_session(limits: MetadataLimits) -> DecodeSession {
    DecodeSession::new(
        DecodePolicy::default()
            .with_output_limits(imij::Limits::NONE)
            .with_metadata_limits(limits)
            .with_max_input_bytes(u64::MAX)
            .with_max_working_bytes(u64::MAX)
            .with_max_work_units(u64::MAX),
    )
}

fn decode_imi_with_meta(
    bytes: &[u8],
    limits: MetadataLimits,
) -> TableResult<(ImageInfo, Vec<u8>, Metadata)> {
    let mut session = make_session(limits);
    let mut out = Vec::new();
    let (info, meta) = session
        .decode_reader(bytes, |_, _, row| {
            out.extend_from_slice(row);
            Ok(())
        })
        .map_err(|e| at!(from_imij(e)))?;
    Ok((info, out, meta))
}

fn make_all_null_column(col_type: &ColumnType, rows: usize) -> ColumnData {
    let valid = Some(vec![0u8; rows]);
    match col_type {
        ColumnType::U8 => ColumnData::U8 {
            values: vec![0; rows],
            valid,
        },
        ColumnType::U16 => ColumnData::U16 {
            values: vec![0; rows],
            valid,
        },
        ColumnType::U32 => ColumnData::U32 {
            values: vec![0; rows],
            valid,
        },
        ColumnType::U64 => ColumnData::U64 {
            values: vec![0; rows],
            valid,
        },
        ColumnType::I8 => ColumnData::I8 {
            values: vec![0; rows],
            valid,
        },
        ColumnType::I16 => ColumnData::I16 {
            values: vec![0; rows],
            valid,
        },
        ColumnType::I32 | ColumnType::Date32 => ColumnData::I32 {
            values: vec![0; rows],
            valid,
        },
        ColumnType::I64
        | ColumnType::Timestamp { .. }
        | ColumnType::Time64 { .. }
        | ColumnType::Duration { .. }
        | ColumnType::Decimal64 { .. } => ColumnData::I64 {
            values: vec![0; rows],
            valid,
        },
        ColumnType::F16 => ColumnData::F16 {
            bits: vec![0; rows],
            valid,
        },
        ColumnType::F32 => ColumnData::F32 {
            values: vec![0.0; rows],
            valid,
        },
        ColumnType::F64 => ColumnData::F64 {
            values: vec![0.0; rows],
            valid,
        },
        ColumnType::Bool => ColumnData::Bool {
            values: vec![0; rows],
            valid,
        },
        ColumnType::Utf8 | ColumnType::Json => ColumnData::Utf8 {
            offsets: vec![0; rows + 1],
            data: Vec::new(),
            valid,
        },
        ColumnType::Binary | ColumnType::Cbor => ColumnData::Binary {
            offsets: vec![0; rows + 1],
            data: Vec::new(),
            valid,
        },
        ColumnType::Dictionary { binary: false, .. } => ColumnData::DictUtf8 {
            codes: vec![0; rows],
            dict: Vec::new(),
            nullable: true,
        },
        ColumnType::Dictionary { binary: true, .. } => ColumnData::DictBinary {
            codes: vec![0; rows],
            dict: Vec::new(),
            nullable: true,
        },
        ColumnType::Decimal128 { .. } => ColumnData::Decimal128 {
            values: vec![0; rows],
            valid,
        },
        ColumnType::Uuid => ColumnData::FixedBinary {
            len: 16,
            data: vec![0; rows * 16],
            valid,
        },
        ColumnType::FixedBinary { len } => ColumnData::FixedBinary {
            len: *len,
            data: vec![0; rows * (*len as usize)],
            valid,
        },
        ColumnType::FixedSizeList { item, len } => ColumnData::FixedSizeList {
            item: *item,
            len: *len,
            data: vec![0; rows * item.byte_width() * (*len as usize)],
            valid,
        },
    }
}

fn make_constant_column(
    col_type: &ColumnType,
    val: &ScalarValue,
    rows: usize,
) -> TableResult<ColumnData> {
    Ok(match (col_type, val) {
        (ColumnType::U8, ScalarValue::Unsigned(v)) => ColumnData::U8 {
            values: vec![*v as u8; rows],
            valid: None,
        },
        (ColumnType::U16, ScalarValue::Unsigned(v)) => ColumnData::U16 {
            values: vec![*v as u16; rows],
            valid: None,
        },
        (ColumnType::U32, ScalarValue::Unsigned(v)) => ColumnData::U32 {
            values: vec![*v as u32; rows],
            valid: None,
        },
        (ColumnType::U64, ScalarValue::Unsigned(v)) => ColumnData::U64 {
            values: vec![*v; rows],
            valid: None,
        },
        (ColumnType::I8, ScalarValue::Signed(v)) => ColumnData::I8 {
            values: vec![*v as i8; rows],
            valid: None,
        },
        (ColumnType::I16, ScalarValue::Signed(v)) => ColumnData::I16 {
            values: vec![*v as i16; rows],
            valid: None,
        },
        (ColumnType::I32 | ColumnType::Date32, ScalarValue::Signed(v)) => ColumnData::I32 {
            values: vec![*v as i32; rows],
            valid: None,
        },
        (
            ColumnType::I64
            | ColumnType::Timestamp { .. }
            | ColumnType::Time64 { .. }
            | ColumnType::Duration { .. }
            | ColumnType::Decimal64 { .. },
            ScalarValue::Signed(v),
        ) => ColumnData::I64 {
            values: vec![*v; rows],
            valid: None,
        },
        (ColumnType::F16, ScalarValue::F16(b)) => ColumnData::F16 {
            bits: vec![*b; rows],
            valid: None,
        },
        (ColumnType::F32, ScalarValue::F32(v)) => ColumnData::F32 {
            values: vec![*v; rows],
            valid: None,
        },
        (ColumnType::F64, ScalarValue::F64(v)) => ColumnData::F64 {
            values: vec![*v; rows],
            valid: None,
        },
        (ColumnType::Bool, ScalarValue::Bool(b)) => ColumnData::Bool {
            values: vec![u8::from(*b); rows],
            valid: None,
        },
        (
            ColumnType::Utf8 | ColumnType::Json | ColumnType::Dictionary { binary: false, .. },
            ScalarValue::Utf8(s),
        ) => ColumnData::DictUtf8 {
            codes: vec![1; rows],
            dict: vec![s.clone()],
            nullable: false,
        },
        (
            ColumnType::Binary | ColumnType::Cbor | ColumnType::Dictionary { binary: true, .. },
            ScalarValue::Bytes(b),
        ) => ColumnData::DictBinary {
            codes: vec![1; rows],
            dict: vec![b.clone()],
            nullable: false,
        },
        (ColumnType::Decimal128 { .. }, ScalarValue::Dec128(v)) => ColumnData::Decimal128 {
            values: vec![*v; rows],
            valid: None,
        },
        _ => {
            return Err(at!(TableError::Corrupt(format!(
                "ConstantInline value {val:?} incompatible with {col_type:?}"
            ))));
        }
    })
}

fn decode_scalar_chunk(
    field: &Field,
    rows: usize,
    bytes: &[u8],
    limits: MetadataLimits,
) -> TableResult<ColumnData> {
    let (info, px, meta) = decode_imi_with_meta(bytes, limits)?;
    let science = ScienceRecords::from_metadata_with_limits(&info, &meta, limits)
        .map_err(|e| at!(from_imij(e)))?;
    let cal = science.calibration.first();

    match field.col_type() {
        ColumnType::U8 => {
            if px.len() < rows {
                return Err(at!(TableError::Corrupt("short u8 chunk".into())));
            }
            let values = px[..rows].to_vec();
            let valid = cal_validity_u(&values, cal, u64::from);
            Ok(ColumnData::U8 { values, valid })
        }
        ColumnType::U16 => {
            let values = read_u16_slice(&px, rows)?;
            let valid = cal_validity_u(&values, cal, u64::from);
            Ok(ColumnData::U16 { values, valid })
        }
        ColumnType::U32 => {
            let values = read_u32_slice(&px, rows)?;
            let valid = cal_validity_u(&values, cal, u64::from);
            Ok(ColumnData::U32 { values, valid })
        }
        ColumnType::U64 => {
            let values = read_u64_slice(&px, rows)?;
            let valid = cal_validity_u(&values, cal, |v| v);
            Ok(ColumnData::U64 { values, valid })
        }
        ColumnType::I8 => {
            if px.len() < rows {
                return Err(at!(TableError::Corrupt("short i8 chunk".into())));
            }
            let values: Vec<i8> = px[..rows].iter().map(|&b| b as i8).collect();
            let valid = cal_validity_i(&values, cal, i64::from);
            Ok(ColumnData::I8 { values, valid })
        }
        ColumnType::I16 => {
            let values = read_i16_slice(&px, rows)?;
            let valid = cal_validity_i(&values, cal, i64::from);
            Ok(ColumnData::I16 { values, valid })
        }
        ColumnType::I32 | ColumnType::Date32 => {
            let values = read_i32_slice(&px, rows)?;
            let valid = cal_validity_i(&values, cal, i64::from);
            Ok(ColumnData::I32 { values, valid })
        }
        ColumnType::I64
        | ColumnType::Timestamp { .. }
        | ColumnType::Time64 { .. }
        | ColumnType::Duration { .. }
        | ColumnType::Decimal64 { .. } => {
            let values = read_i64_slice(&px, rows)?;
            let valid = cal_validity_i(&values, cal, |v| v);
            Ok(ColumnData::I64 { values, valid })
        }
        ColumnType::F16 => {
            let bits = read_u16_slice(&px, rows)?;
            let valid = cal.and_then(|c| {
                let mut v = Vec::with_capacity(rows);
                let mut any_null = false;
                for &b in &bits {
                    let missing = c.is_missing_f16_bits(b);
                    any_null |= missing;
                    v.push(u8::from(!missing));
                }
                any_null.then_some(v)
            });
            Ok(ColumnData::F16 { bits, valid })
        }
        ColumnType::F32 => {
            let values = read_f32_slice(&px, rows)?;
            let valid = cal.and_then(|c| {
                let mut v = Vec::with_capacity(rows);
                let mut any_null = false;
                for &x in &values {
                    let missing = c.is_missing_f32_bits(x.to_bits());
                    any_null |= missing;
                    v.push(u8::from(!missing));
                }
                any_null.then_some(v)
            });
            Ok(ColumnData::F32 { values, valid })
        }
        ColumnType::F64 => {
            let values = read_f64_slice(&px, rows)?;
            let valid = cal.and_then(|c| {
                let mut v = Vec::with_capacity(rows);
                let mut any_null = false;
                for &x in &values {
                    let missing = c.is_missing_f64_bits(x.to_bits());
                    any_null |= missing;
                    v.push(u8::from(!missing));
                }
                any_null.then_some(v)
            });
            Ok(ColumnData::F64 { values, valid })
        }
        ColumnType::Bool => {
            if px.len() < rows {
                return Err(at!(TableError::Corrupt("short bool chunk".into())));
            }
            let mut values = Vec::with_capacity(rows);
            let mut valid_v = Vec::with_capacity(rows);
            let mut any_null = false;
            for &b in &px[..rows] {
                if b >= 2 || cal.is_some_and(|c| c.is_missing_u64(u64::from(b))) {
                    values.push(0);
                    valid_v.push(0);
                    any_null = true;
                } else {
                    values.push(u8::from(b != 0));
                    valid_v.push(1);
                }
            }
            Ok(ColumnData::Bool {
                values,
                valid: any_null.then_some(valid_v),
            })
        }
        ColumnType::Uuid => {
            let need = rows * 16;
            if px.len() < need {
                return Err(at!(TableError::Corrupt("short uuid chunk".into())));
            }
            Ok(ColumnData::FixedBinary {
                len: 16,
                data: px[..need].to_vec(),
                valid: None,
            })
        }
        ColumnType::FixedBinary { len } => {
            let need = rows * (*len as usize);
            if px.len() < need {
                return Err(at!(TableError::Corrupt("short fixed_bin chunk".into())));
            }
            Ok(ColumnData::FixedBinary {
                len: *len,
                data: px[..need].to_vec(),
                valid: None,
            })
        }
        ColumnType::FixedSizeList { item, len } => {
            let need = rows * item.byte_width() * (*len as usize);
            if px.len() < need {
                return Err(at!(TableError::Corrupt("short fixed_list chunk".into())));
            }
            Ok(ColumnData::FixedSizeList {
                item: *item,
                len: *len,
                data: px[..need].to_vec(),
                valid: None,
            })
        }
        other => Err(at!(TableError::Corrupt(format!(
            "ImiScalar invalid for column type {other:?}"
        )))),
    }
}

fn cal_validity_u<T: Copy>(
    values: &[T],
    cal: Option<&ChannelCalibration>,
    to_u64: impl Fn(T) -> u64,
) -> Validity {
    let c = cal?;
    let mut valid = Vec::with_capacity(values.len());
    let mut any_null = false;
    for &x in values {
        let missing = c.is_missing_u64(to_u64(x));
        any_null |= missing;
        valid.push(u8::from(!missing));
    }
    any_null.then_some(valid)
}

fn cal_validity_i<T: Copy>(
    values: &[T],
    cal: Option<&ChannelCalibration>,
    to_i64: impl Fn(T) -> i64,
) -> Validity {
    let c = cal?;
    let mut valid = Vec::with_capacity(values.len());
    let mut any_null = false;
    for &x in values {
        let missing = c.is_missing_i64(to_i64(x));
        any_null |= missing;
        valid.push(u8::from(!missing));
    }
    any_null.then_some(valid)
}

fn decode_catg_dict_chunk(
    field: &Field,
    rows: usize,
    bytes: &[u8],
    limits: MetadataLimits,
) -> TableResult<ColumnData> {
    let (info, px, meta) = decode_imi_with_meta(bytes, limits)?;
    let science = ScienceRecords::from_metadata_with_limits(&info, &meta, limits)
        .map_err(|e| at!(from_imij(e)))?;
    let cats = science.categories.first().ok_or_else(|| {
        at!(TableError::Corrupt(
            "ImiCatgDict missing cATG record".into()
        ))
    })?;
    let codes: Vec<u32> = match info.sample {
        SampleType::U8 => {
            if px.len() < rows {
                return Err(at!(TableError::Corrupt("short u8 dict codes".into())));
            }
            px[..rows].iter().map(|&b| u32::from(b)).collect()
        }
        SampleType::U16 => read_u16_slice(&px, rows)?
            .into_iter()
            .map(u32::from)
            .collect(),
        SampleType::U32 => read_u32_slice(&px, rows)?,
        _ => {
            return Err(at!(TableError::Corrupt(
                "ImiCatgDict codes must be U8/U16/U32".into()
            )));
        }
    };
    let nullable = science
        .calibration
        .first()
        .is_some_and(|c| c.is_missing_u64(0))
        || field.is_nullable();
    let is_binary = matches!(
        field.col_type(),
        ColumnType::Binary | ColumnType::Cbor | ColumnType::Dictionary { binary: true, .. }
    );
    if is_binary {
        let mut dict = Vec::with_capacity(cats.len());
        for c in cats {
            if let Some(raw) = &c.raw_name {
                dict.push(raw.clone());
            } else if let Some(s) = &c.name {
                dict.push(s.as_bytes().to_vec());
            } else {
                dict.push(Vec::new());
            }
        }
        for &code in &codes {
            if code > dict.len() as u32 || (code == 0 && !nullable) {
                return Err(at!(TableError::Corrupt("dict code out of bounds".into())));
            }
        }
        Ok(ColumnData::DictBinary {
            codes,
            dict,
            nullable,
        })
    } else {
        let mut dict = Vec::with_capacity(cats.len());
        for c in cats {
            if let Some(s) = &c.name {
                dict.push(s.clone());
            } else if let Some(raw) = &c.raw_name {
                let s = String::from_utf8(raw.clone())
                    .map_err(|_| at!(TableError::Corrupt("non-UTF-8 in UTF-8 dict".into())))?;
                dict.push(s);
            } else {
                dict.push(String::new());
            }
        }
        for &code in &codes {
            if code > dict.len() as u32 || (code == 0 && !nullable) {
                return Err(at!(TableError::Corrupt("dict code out of bounds".into())));
            }
        }
        Ok(ColumnData::DictUtf8 {
            codes,
            dict,
            nullable,
        })
    }
}

fn decode_varbyte_chunk(
    field: &Field,
    rows: usize,
    bytes: &[u8],
    limits: MetadataLimits,
) -> TableResult<ColumnData> {
    let mut session = make_session(limits);
    let planar = decode_planar_with_session(bytes, &mut session).map_err(|e| at!(from_imij(e)))?;
    if planar.planes().len() != 2 {
        return Err(at!(TableError::Corrupt(
            "ImiPlanarVarByte requires 2 planes".into()
        )));
    }
    let p0 = &planar.planes()[0];
    let p1 = &planar.planes()[1];
    let len_sample = planar.info().planes()[0].sample();
    let is_u64 = match len_sample {
        SampleType::U32 => false,
        SampleType::U64 => true,
        _ => {
            return Err(at!(TableError::Corrupt(
                "ImiPlanarVarByte Plane 0 must be U32 or U64".into()
            )));
        }
    };
    let mut offsets = Vec::with_capacity(rows + 1);
    offsets.push(0u64);
    let mut valid_v = Vec::with_capacity(rows);
    let mut any_null = false;
    let mut cursor = 0u64;
    if is_u64 {
        let lens = read_u64_slice(p0.data(), rows)?;
        for l in lens {
            if l == u64::MAX {
                any_null = true;
                valid_v.push(0);
            } else {
                cursor = cursor
                    .checked_add(l)
                    .ok_or_else(|| at!(TableError::Corrupt("varbyte length overflow".into())))?;
                valid_v.push(1);
            }
            offsets.push(cursor);
        }
    } else {
        let lens = read_u32_slice(p0.data(), rows)?;
        for l in lens {
            if l == u32::MAX {
                any_null = true;
                valid_v.push(0);
            } else {
                cursor = cursor
                    .checked_add(u64::from(l))
                    .ok_or_else(|| at!(TableError::Corrupt("varbyte length overflow".into())))?;
                valid_v.push(1);
            }
            offsets.push(cursor);
        }
    }
    let total_bytes = usize::try_from(cursor)
        .map_err(|_| at!(TableError::TooLarge("varbyte data exceeds usize".into())))?;
    if p1.data().len() < total_bytes {
        return Err(at!(TableError::Corrupt(
            "ImiPlanarVarByte Plane 1 shorter than sum of lengths".into()
        )));
    }
    let data = p1.data()[..total_bytes].to_vec();
    let is_utf8 = matches!(field.col_type(), ColumnType::Utf8 | ColumnType::Json);
    if is_utf8 {
        // Single-pass UTF-8 validation across concatenated bytes + boundary check!
        std::str::from_utf8(&data)
            .map_err(|_| at!(TableError::Corrupt("invalid UTF-8 in varbyte plane".into())))?;
        for &off in &offsets[1..rows] {
            let idx = off as usize;
            if idx < data.len() && (data[idx] & 0xC0) == 0x80 {
                return Err(at!(TableError::Corrupt(
                    "UTF-8 string splits multi-byte codepoint".into()
                )));
            }
        }
        Ok(ColumnData::Utf8 {
            offsets,
            data,
            valid: any_null.then_some(valid_v),
        })
    } else {
        Ok(ColumnData::Binary {
            offsets,
            data,
            valid: any_null.then_some(valid_v),
        })
    }
}

fn decode_masked_chunk(
    field: &Field,
    rows: usize,
    bytes: &[u8],
    limits: MetadataLimits,
) -> TableResult<ColumnData> {
    let mut session = make_session(limits);
    let planar = decode_planar_with_session(bytes, &mut session).map_err(|e| at!(from_imij(e)))?;
    if planar.planes().len() != 2 {
        return Err(at!(TableError::Corrupt(
            "ImiPlanarMasked requires 2 planes".into()
        )));
    }
    let p0 = planar.planes()[0].data();
    let p1 = planar.planes()[1].data();
    let p1_spec = planar.info().planes()[1];
    let (p1_w, _p1_h) = planar.info().plane_dimensions(1).unwrap();

    // Extract per-row validity mask.
    let valid_v: Vec<u8> = match field.col_type() {
        ColumnType::Uuid | ColumnType::FixedBinary { .. } | ColumnType::FixedSizeList { .. } => {
            let stride = p1_w as usize;
            if p1.len() < rows * stride {
                return Err(at!(TableError::Corrupt("short fixed mask plane".into())));
            }
            if p1_spec.hx() > 1 {
                p1[..rows].iter().map(|&b| u8::from(b != 0)).collect()
            } else {
                (0..rows).map(|r| u8::from(p1[r * stride] != 0)).collect()
            }
        }
        _ => {
            if p1.len() < rows {
                return Err(at!(TableError::Corrupt("short mask plane".into())));
            }
            p1[..rows].iter().map(|&b| u8::from(b != 0)).collect()
        }
    };
    let valid = Some(valid_v);

    match field.col_type() {
        ColumnType::U8 => Ok(ColumnData::U8 {
            values: p0[..rows].to_vec(),
            valid,
        }),
        ColumnType::U16 => Ok(ColumnData::U16 {
            values: read_u16_slice(p0, rows)?,
            valid,
        }),
        ColumnType::U32 => Ok(ColumnData::U32 {
            values: read_u32_slice(p0, rows)?,
            valid,
        }),
        ColumnType::U64 => Ok(ColumnData::U64 {
            values: read_u64_slice(p0, rows)?,
            valid,
        }),
        ColumnType::I8 => Ok(ColumnData::I8 {
            values: p0[..rows].iter().map(|&b| b as i8).collect(),
            valid,
        }),
        ColumnType::I16 => Ok(ColumnData::I16 {
            values: read_i16_slice(p0, rows)?,
            valid,
        }),
        ColumnType::I32 | ColumnType::Date32 => Ok(ColumnData::I32 {
            values: read_i32_slice(p0, rows)?,
            valid,
        }),
        ColumnType::I64
        | ColumnType::Timestamp { .. }
        | ColumnType::Time64 { .. }
        | ColumnType::Duration { .. }
        | ColumnType::Decimal64 { .. } => Ok(ColumnData::I64 {
            values: read_i64_slice(p0, rows)?,
            valid,
        }),
        ColumnType::F16 => Ok(ColumnData::F16 {
            bits: read_u16_slice(p0, rows)?,
            valid,
        }),
        ColumnType::F32 => Ok(ColumnData::F32 {
            values: read_f32_slice(p0, rows)?,
            valid,
        }),
        ColumnType::F64 => Ok(ColumnData::F64 {
            values: read_f64_slice(p0, rows)?,
            valid,
        }),
        ColumnType::Bool => Ok(ColumnData::Bool {
            values: p0[..rows].iter().map(|&b| u8::from(b != 0)).collect(),
            valid,
        }),
        ColumnType::Uuid => Ok(ColumnData::FixedBinary {
            len: 16,
            data: p0[..rows * 16].to_vec(),
            valid,
        }),
        ColumnType::FixedBinary { len } => Ok(ColumnData::FixedBinary {
            len: *len,
            data: p0[..rows * (*len as usize)].to_vec(),
            valid,
        }),
        ColumnType::FixedSizeList { item, len } => Ok(ColumnData::FixedSizeList {
            item: *item,
            len: *len,
            data: p0[..rows * item.byte_width() * (*len as usize)].to_vec(),
            valid,
        }),
        other => Err(at!(TableError::Corrupt(format!(
            "ImiPlanarMasked unsupported for {other:?}"
        )))),
    }
}

fn decode_dec128_chunk(
    rows: usize,
    bytes: &[u8],
    limits: MetadataLimits,
) -> TableResult<ColumnData> {
    let mut session = make_session(limits);
    let planar = decode_planar_with_session(bytes, &mut session).map_err(|e| at!(from_imij(e)))?;
    let nplanes = planar.planes().len();
    if nplanes != 2 && nplanes != 3 {
        return Err(at!(TableError::Corrupt(
            "ImiPlanarDec128 requires 2 or 3 planes".into()
        )));
    }
    let lo = read_u64_slice(planar.planes()[0].data(), rows)?;
    let hi = read_i64_slice(planar.planes()[1].data(), rows)?;
    let mut values = Vec::with_capacity(rows);
    for i in 0..rows {
        let v = (i128::from(hi[i]) << 64) | i128::from(lo[i]);
        values.push(v);
    }
    let valid = if nplanes == 3 {
        let m = planar.planes()[2].data();
        if m.len() < rows {
            return Err(at!(TableError::Corrupt("short dec128 mask plane".into())));
        }
        Some(m[..rows].iter().map(|&b| u8::from(b != 0)).collect())
    } else {
        None
    };
    Ok(ColumnData::Decimal128 { values, valid })
}

fn read_u16_slice(px: &[u8], rows: usize) -> TableResult<Vec<u16>> {
    let need = rows * 2;
    if px.len() < need {
        return Err(at!(TableError::Corrupt("short u16 chunk".into())));
    }
    Ok(px[..need]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect())
}
fn read_u32_slice(px: &[u8], rows: usize) -> TableResult<Vec<u32>> {
    let need = rows * 4;
    if px.len() < need {
        return Err(at!(TableError::Corrupt("short u32 chunk".into())));
    }
    Ok(px[..need]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect())
}
fn read_u64_slice(px: &[u8], rows: usize) -> TableResult<Vec<u64>> {
    let need = rows * 8;
    if px.len() < need {
        return Err(at!(TableError::Corrupt("short u64 chunk".into())));
    }
    Ok(px[..need]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c))
        .collect())
}
fn read_i16_slice(px: &[u8], rows: usize) -> TableResult<Vec<i16>> {
    let need = rows * 2;
    if px.len() < need {
        return Err(at!(TableError::Corrupt("short i16 chunk".into())));
    }
    Ok(px[..need]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| i16::from_le_bytes(c))
        .collect())
}
fn read_i32_slice(px: &[u8], rows: usize) -> TableResult<Vec<i32>> {
    let need = rows * 4;
    if px.len() < need {
        return Err(at!(TableError::Corrupt("short i32 chunk".into())));
    }
    Ok(px[..need]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect())
}
fn read_i64_slice(px: &[u8], rows: usize) -> TableResult<Vec<i64>> {
    let need = rows * 8;
    if px.len() < need {
        return Err(at!(TableError::Corrupt("short i64 chunk".into())));
    }
    Ok(px[..need]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| i64::from_le_bytes(c))
        .collect())
}
fn read_f32_slice(px: &[u8], rows: usize) -> TableResult<Vec<f32>> {
    let need = rows * 4;
    if px.len() < need {
        return Err(at!(TableError::Corrupt("short f32 chunk".into())));
    }
    Ok(px[..need]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}
fn read_f64_slice(px: &[u8], rows: usize) -> TableResult<Vec<f64>> {
    let need = rows * 8;
    if px.len() < need {
        return Err(at!(TableError::Corrupt("short f64 chunk".into())));
    }
    Ok(px[..need]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect())
}
