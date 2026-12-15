//! Physical V4 `.imi` column-chunk encoder & decoder for all 8 `imi.tabular.v1`
//! encodings (`AllNull`, `ConstantInline`, `ImiScalar`, `ImiBilevel`, `ImiCatgDict`,
//! `ImiPlanarVarByte`, `ImiPlanarMasked`, `ImiPlanarDec128`).

mod decode;
mod encode_numeric;
mod encode_var;

use imij::science::{ChannelCalibration, ScienceRecords};
use imij::v4::FastLzPreset;
use imij::{
    DecodeSpeed, ImageInfo, ImageRef, ImiEncoderConfig, LosslessTuning, Metadata, PlanarInfo,
    PlanarRole, PlaneSlice, PlaneSpec, SampleType, encode_planar_with_configs,
};
use whereat::at;

use crate::batch::ColumnData;
use crate::error::{TableError, TableResult, from_imij};
use crate::manifest::ColChunkMeta;
use crate::schema::Field;

pub(crate) use decode::{ChunkBudget, column_bounds, decode_column_chunk, reserved};
use encode_numeric::{
    encode_bool_chunk, encode_f16_chunk, encode_f32_chunk, encode_f64_chunk, encode_signed_chunk,
    encode_unsigned_chunk,
};
use encode_var::{encode_dec128_chunk, encode_fixed_chunk, encode_varbyte_or_dict_chunk};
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
                tuning = tuning
                    .with_fast_lz(Some(FastLzPreset::UltraFast))
                    .with_fast_lz_backend(imij::FastLzBackend::Minlz);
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

pub(super) fn fold_1d(rows: usize, max_w: usize) -> (u32, u32) {
    let fw = max_w.min(rows.max(1));
    let fh = rows.div_ceil(fw);
    (fw as u32, fh as u32)
}

pub(super) fn encode_scalar_imi(
    info: &ImageInfo,
    pixels: &[u8],
    meta: &Metadata,
    cfg: &ImiEncoderConfig,
) -> TableResult<Vec<u8>> {
    cfg.encode_samples(ImageRef::packed(pixels, info), meta)
        .map_err(|e| at!(from_imij(e)))
}

pub(super) fn build_single_calb_meta(
    info: &ImageInfo,
    cal: ChannelCalibration,
) -> TableResult<Metadata> {
    let mut meta = Metadata::default();
    let mut rec = ScienceRecords::default();
    rec.calibration.push(cal);
    rec.write_metadata(info, &mut meta)
        .map_err(|e| at!(from_imij(e)))?;
    Ok(meta)
}

pub(super) fn encode_planar_masked_imi(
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

pub(super) fn pad_repeat_le<T: Copy>(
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

pub(super) fn pad_mask(valid: &[u8], total_elems: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(total_elems);
    out.extend(valid.iter().map(|&v| u8::from(v != 0)));
    let last = *out.last().unwrap_or(&0);
    out.resize(total_elems, last);
    out
}
