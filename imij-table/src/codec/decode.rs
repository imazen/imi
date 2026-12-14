//! Physical V4 `.imi` column-chunk decoder for all 8 `imi.tabular.v1` encodings.

use imij::decode_resources::{DecodePolicy, DecodeSession};
use imij::science::{ChannelCalibration, ScienceRecords};
use imij::{ImageInfo, Metadata, MetadataLimits, SampleType, decode_planar_with_session};
use whereat::at;

use crate::batch::{ColumnData, Validity};
use crate::error::{TableError, TableResult, from_imij};
use crate::manifest::{ChunkEncoding, ColChunkMeta, ScalarValue};
use crate::schema::{ColumnType, Field};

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
