//! Physical V4 `.imi` column-chunk decoder for all 8 `imi.tabular.v1` encodings.

use how_far::Stop;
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

fn too_large() -> whereat::At<TableError> {
    at!(TableError::TooLarge("column allocation or extent".into()))
}

pub(crate) fn reserved<T>(len: usize) -> TableResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| too_large())?;
    Ok(out)
}

fn extent(rows: usize, width: usize) -> TableResult<usize> {
    rows.checked_mul(width).ok_or_else(too_large)
}

fn fixed_width(ty: &ColumnType) -> TableResult<Option<usize>> {
    Ok(match ty {
        ColumnType::FixedSizeList { item, len } => Some(extent(*len as usize, item.byte_width())?),
        _ => ty.fixed_byte_width(),
    })
}

// Materialized values (including a possible validity byte per row), and
// primary/plane bytes required by the declared geometry before any blob read.
pub(crate) fn column_bounds(
    field: &Field,
    chunk: &ColChunkMeta,
    rows: usize,
) -> TableResult<(u64, u64)> {
    let ty = field.col_type();
    let width = fixed_width(ty)?;
    let inline = chunk.inline_val();
    let value_bytes = match (width, inline) {
        (Some(width), _) => extent(rows, width)?,
        (_, Some(ScalarValue::Utf8(s))) => extent(rows, 4)?
            .checked_add(s.len() + size_of::<String>())
            .ok_or_else(too_large)?,
        (_, Some(ScalarValue::Bytes(b))) => extent(rows, 4)?
            .checked_add(b.len() + size_of::<Vec<u8>>())
            .ok_or_else(too_large)?,
        (_, _)
            if matches!(ty, ColumnType::Dictionary { .. })
                || chunk.encoding() == ChunkEncoding::ImiCatgDict =>
        {
            extent(rows, 4)?
        }
        _ => extent(rows.checked_add(1).ok_or_else(too_large)?, 8)?,
    };
    let logical = value_bytes.checked_add(rows).ok_or_else(too_large)? as u64;
    let Some(fw) = chunk.fold_width() else {
        return Ok((logical, 0));
    };
    let fw = fw as usize;
    let padded = extent(rows.div_ceil(fw), fw)?;
    let fixed_lanes = matches!(
        ty,
        ColumnType::Uuid | ColumnType::FixedBinary { .. } | ColumnType::FixedSizeList { .. }
    );
    let raster = match chunk.encoding() {
        ChunkEncoding::ImiScalar | ChunkEncoding::ImiPlanarMasked if fixed_lanes => value_bytes,
        ChunkEncoding::ImiScalar | ChunkEncoding::ImiBilevel | ChunkEncoding::ImiPlanarMasked => {
            extent(padded, width.unwrap_or(1))?
        }
        ChunkEncoding::ImiPlanarDec128 => extent(padded, 16)?,
        ChunkEncoding::ImiCatgDict => padded,
        ChunkEncoding::ImiPlanarVarByte => extent(padded, 4)?,
        _ => 0,
    };
    Ok((logical, raster as u64))
}

#[derive(Clone, Copy)]
pub(crate) struct ChunkBudget<'a> {
    pub metadata: MetadataLimits,
    pub space: u64,
    pub stop: &'a dyn Stop,
}

impl<'a> ChunkBudget<'a> {
    fn check(self) -> TableResult<()> {
        crate::error::check_stop(self.stop)
    }

    // Leave two raster allowances for the codec output and table conversion
    // buffers. Charge scratch separately. Science records and their copied
    // labels have expanded wire bytes plus decoded entry/object overhead.
    fn metadata_limits(self) -> MetadataLimits {
        let bytes = self
            .metadata
            .max_metadata_bytes()
            .min(self.space / (4 * 128));
        self.metadata
            .with_max_metadata_bytes(bytes)
            .with_max_single_chunk_bytes(self.metadata.max_single_chunk_bytes().min(bytes))
            .with_max_string_bytes(self.metadata.max_string_bytes().min(bytes))
    }

    fn session(self, input: usize) -> DecodeSession<impl Fn() -> bool + Sync + 'a> {
        let mut output = imij::Limits::DEFAULT;
        output.max_bytes = self.space / 4;
        output.max_pixels = output.max_pixels.min(output.max_bytes);
        DecodeSession::with_cancel(
            DecodePolicy::default()
                .with_output_limits(output)
                .with_metadata_limits(self.metadata_limits())
                .with_max_input_bytes(input as u64)
                .with_max_working_bytes(self.space / 4)
                .with_max_work_units(self.space.saturating_mul(128).min(8 << 30)),
            move || self.stop.check().is_err(),
        )
    }

    fn fill<T: Copy>(self, value: T, len: usize) -> TableResult<Vec<T>> {
        let mut out = reserved(len)?;
        let step = 4096;
        while out.len() < len {
            self.check()?;
            out.resize(len.min(out.len() + step), value);
        }
        Ok(out)
    }

    fn map<A, B>(
        self,
        len: usize,
        items: impl IntoIterator<Item = A>,
        map: impl Fn(A) -> B,
    ) -> TableResult<Vec<B>> {
        let mut out = reserved(len)?;
        for (i, item) in items.into_iter().enumerate() {
            if i % 4096 == 0 {
                self.check()?;
            }
            out.push(map(item));
        }
        Ok(out)
    }
    fn copy(self, bytes: &[u8]) -> TableResult<Vec<u8>> {
        self.map(bytes.len(), bytes.iter().copied(), |byte| byte)
    }

    fn text(self, bytes: &[u8]) -> TableResult<String> {
        String::from_utf8(self.copy(bytes)?)
            .map_err(|_| at!(TableError::Corrupt("non-UTF-8 dictionary label".into())))
    }
}

/// Decode one physical column chunk back into a column of length `rows`.
pub(crate) fn decode_column_chunk(
    field: &Field,
    meta: &ColChunkMeta,
    rows: usize,
    blob: Option<&[u8]>,
    budget: ChunkBudget<'_>,
) -> TableResult<ColumnData> {
    budget.check()?;
    let encoding = meta.encoding();
    match encoding {
        ChunkEncoding::AllNull => return make_all_null_column(field.col_type(), rows, budget),
        ChunkEncoding::ConstantInline => {
            let val = meta
                .inline_val()
                .ok_or_else(|| at!(TableError::Corrupt("missing inline value".into())))?;
            return make_constant_column(field.col_type(), val, rows, budget);
        }
        _ => {}
    }

    let bytes = blob.ok_or_else(|| at!(TableError::Corrupt("missing column blob".into())))?;
    let header =
        imij::v4::header(bytes, (64 << 10).min(budget.space / 4)).map_err(|e| at!(from_imij(e)))?;
    let info = &header.info;
    let fw = meta
        .fold_width()
        .ok_or_else(|| at!(TableError::Corrupt("missing fold width".into())))?;
    let physical_width = match &header.planar {
        Some(planar) => planar.plane_dimensions(0).map_err(|e| at!(from_imij(e)))?.0,
        None => info.width,
    };
    if physical_width != fw {
        return Err(at!(TableError::Corrupt(
            "physical fold width differs from manifest".into()
        )));
    }
    if matches!(
        encoding,
        ChunkEncoding::ImiScalar | ChunkEncoding::ImiBilevel | ChunkEncoding::ImiCatgDict
    ) {
        let expected_height = if matches!(
            field.col_type(),
            ColumnType::Uuid | ColumnType::FixedBinary { .. } | ColumnType::FixedSizeList { .. }
        ) {
            rows
        } else {
            rows.div_ceil(fw as usize)
        };
        let valid_sample = match encoding {
            ChunkEncoding::ImiBilevel => {
                matches!(field.col_type(), ColumnType::Bool)
                    && info.sample == SampleType::U8
                    && info.channel_bits(0) == Some(1)
            }
            ChunkEncoding::ImiCatgDict => matches!(
                info.sample,
                SampleType::U8 | SampleType::U16 | SampleType::U32
            ),
            _ => match field.col_type() {
                ColumnType::FixedSizeList { item, .. } => item.sample_type() == info.sample,
                ty => ty.scalar_sample_type().unwrap_or(SampleType::U8) == info.sample,
            },
        };
        if info.channels != imij::Channels::Scalar
            || info.height as usize != expected_height
            || header.planar.is_some()
            || !valid_sample
        {
            return Err(at!(TableError::Corrupt(
                "column raster does not match schema".into()
            )));
        }
    }
    let bytes_out = if let Some(planar) = &header.planar {
        let mask = |p: imij::PlaneSpec| p.sample() == SampleType::U8 && p.effective_bits() == 1;
        let correct = match (encoding, planar.planes()) {
            (ChunkEncoding::ImiPlanarVarByte, [lengths, raw]) => {
                matches!(lengths.sample(), SampleType::U32 | SampleType::U64)
                    && raw.sample() == SampleType::U8
            }
            (ChunkEncoding::ImiPlanarMasked, [data, valid]) => {
                let expected = match field.col_type() {
                    ColumnType::FixedSizeList { item, .. } => item.sample_type(),
                    ty => ty.scalar_sample_type().unwrap_or(SampleType::U8),
                };
                data.sample() == expected && mask(*valid)
            }
            (ChunkEncoding::ImiPlanarDec128, [lo, hi, rest @ ..]) => {
                matches!(field.col_type(), ColumnType::Decimal128 { .. })
                    && lo.sample() == SampleType::U64
                    && hi.sample() == SampleType::I64
                    && (rest.is_empty() || matches!(rest, [valid] if mask(*valid)))
            }
            _ => false,
        };
        if !correct {
            return Err(at!(TableError::Corrupt(
                "physical planes do not match schema".into()
            )));
        }
        planar.total_buffer_len_u64()
    } else {
        info.checked_buffer_len().map(|len| len as u64)
    }
    .ok_or_else(too_large)?;
    if bytes_out > budget.space / 4 {
        return Err(too_large());
    }
    match encoding {
        ChunkEncoding::ImiScalar => decode_scalar_chunk(field, rows, bytes, budget),
        ChunkEncoding::ImiBilevel => {
            let (_, mut px, _) = decode_imi_with_meta(bytes, budget)?;
            px.truncate(rows);
            Ok(ColumnData::Bool {
                values: px,
                valid: None,
            })
        }
        ChunkEncoding::ImiCatgDict => decode_catg_dict_chunk(field, rows, bytes, budget),
        ChunkEncoding::ImiPlanarVarByte => decode_varbyte_chunk(field, rows, bytes, budget),
        ChunkEncoding::ImiPlanarMasked => decode_masked_chunk(field, rows, bytes, budget),
        ChunkEncoding::ImiPlanarDec128 => decode_dec128_chunk(rows, bytes, budget),
        _ => unreachable!(),
    }
}

fn decode_imi_with_meta(
    bytes: &[u8],
    budget: ChunkBudget<'_>,
) -> TableResult<(ImageInfo, Vec<u8>, Metadata)> {
    let mut session = budget.session(bytes.len());
    let mut out = Vec::new();
    let (info, meta) = session
        .decode_reader(bytes, |info, y, row| {
            if y == 0 {
                let len = info.checked_buffer_len().ok_or(imij::Error::TooLarge)?;
                out.try_reserve_exact(len)
                    .map_err(|_| imij::Error::TooLarge)?;
            }
            out.extend_from_slice(row);
            Ok(())
        })
        .map_err(|e| at!(from_imij(e)))?;
    Ok((info, out, meta))
}

fn make_all_null_column(
    col_type: &ColumnType,
    rows: usize,
    budget: ChunkBudget<'_>,
) -> TableResult<ColumnData> {
    let valid = Some(budget.fill(0u8, rows)?);
    Ok(match col_type {
        ColumnType::U8 => ColumnData::U8 {
            values: budget.fill(0, rows)?,
            valid,
        },
        ColumnType::U16 => ColumnData::U16 {
            values: budget.fill(0, rows)?,
            valid,
        },
        ColumnType::U32 => ColumnData::U32 {
            values: budget.fill(0, rows)?,
            valid,
        },
        ColumnType::U64 => ColumnData::U64 {
            values: budget.fill(0, rows)?,
            valid,
        },
        ColumnType::I8 => ColumnData::I8 {
            values: budget.fill(0, rows)?,
            valid,
        },
        ColumnType::I16 => ColumnData::I16 {
            values: budget.fill(0, rows)?,
            valid,
        },
        ColumnType::I32 | ColumnType::Date32 => ColumnData::I32 {
            values: budget.fill(0, rows)?,
            valid,
        },
        ColumnType::I64
        | ColumnType::Timestamp { .. }
        | ColumnType::Time64 { .. }
        | ColumnType::Duration { .. }
        | ColumnType::Decimal64 { .. } => ColumnData::I64 {
            values: budget.fill(0, rows)?,
            valid,
        },
        ColumnType::F16 => ColumnData::F16 {
            bits: budget.fill(0, rows)?,
            valid,
        },
        ColumnType::F32 => ColumnData::F32 {
            values: budget.fill(0.0, rows)?,
            valid,
        },
        ColumnType::F64 => ColumnData::F64 {
            values: budget.fill(0.0, rows)?,
            valid,
        },
        ColumnType::Bool => ColumnData::Bool {
            values: budget.fill(0, rows)?,
            valid,
        },
        ColumnType::Utf8 | ColumnType::Json => ColumnData::Utf8 {
            offsets: budget.fill(0, rows.checked_add(1).ok_or_else(too_large)?)?,
            data: Vec::new(),
            valid,
        },
        ColumnType::Binary | ColumnType::Cbor => ColumnData::Binary {
            offsets: budget.fill(0, rows.checked_add(1).ok_or_else(too_large)?)?,
            data: Vec::new(),
            valid,
        },
        ColumnType::Dictionary { binary: false, .. } => ColumnData::DictUtf8 {
            codes: budget.fill(0, rows)?,
            dict: Vec::new(),
            nullable: true,
        },
        ColumnType::Dictionary { binary: true, .. } => ColumnData::DictBinary {
            codes: budget.fill(0, rows)?,
            dict: Vec::new(),
            nullable: true,
        },
        ColumnType::Decimal128 { .. } => ColumnData::Decimal128 {
            values: budget.fill(0, rows)?,
            valid,
        },
        ColumnType::Uuid => ColumnData::FixedBinary {
            len: 16,
            data: budget.fill(0, extent(rows, 16)?)?,
            valid,
        },
        ColumnType::FixedBinary { len } => ColumnData::FixedBinary {
            len: *len,
            data: budget.fill(0, extent(rows, *len as usize)?)?,
            valid,
        },
        ColumnType::FixedSizeList { item, len } => ColumnData::FixedSizeList {
            item: *item,
            len: *len,
            data: budget.fill(0, extent(rows, extent(item.byte_width(), *len as usize)?)?)?,
            valid,
        },
    })
}

fn make_constant_column(
    col_type: &ColumnType,
    val: &ScalarValue,
    rows: usize,
    budget: ChunkBudget<'_>,
) -> TableResult<ColumnData> {
    Ok(match (col_type, val) {
        (ColumnType::U8, ScalarValue::Unsigned(v)) => ColumnData::U8 {
            values: budget.fill(
                u8::try_from(*v)
                    .map_err(|_| at!(TableError::Corrupt("inline integer out of range".into())))?,
                rows,
            )?,
            valid: None,
        },
        (ColumnType::U16, ScalarValue::Unsigned(v)) => ColumnData::U16 {
            values: budget.fill(
                u16::try_from(*v)
                    .map_err(|_| at!(TableError::Corrupt("inline integer out of range".into())))?,
                rows,
            )?,
            valid: None,
        },
        (ColumnType::U32, ScalarValue::Unsigned(v)) => ColumnData::U32 {
            values: budget.fill(
                u32::try_from(*v)
                    .map_err(|_| at!(TableError::Corrupt("inline integer out of range".into())))?,
                rows,
            )?,
            valid: None,
        },
        (ColumnType::U64, ScalarValue::Unsigned(v)) => ColumnData::U64 {
            values: budget.fill(*v, rows)?,
            valid: None,
        },
        (ColumnType::I8, ScalarValue::Signed(v)) => ColumnData::I8 {
            values: budget.fill(
                i8::try_from(*v)
                    .map_err(|_| at!(TableError::Corrupt("inline integer out of range".into())))?,
                rows,
            )?,
            valid: None,
        },
        (ColumnType::I16, ScalarValue::Signed(v)) => ColumnData::I16 {
            values: budget.fill(
                i16::try_from(*v)
                    .map_err(|_| at!(TableError::Corrupt("inline integer out of range".into())))?,
                rows,
            )?,
            valid: None,
        },
        (ColumnType::I32 | ColumnType::Date32, ScalarValue::Signed(v)) => ColumnData::I32 {
            values: budget.fill(
                i32::try_from(*v)
                    .map_err(|_| at!(TableError::Corrupt("inline integer out of range".into())))?,
                rows,
            )?,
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
            values: budget.fill(*v, rows)?,
            valid: None,
        },
        (ColumnType::F16, ScalarValue::F16(b)) => ColumnData::F16 {
            bits: budget.fill(*b, rows)?,
            valid: None,
        },
        (ColumnType::F32, ScalarValue::F32(v)) => ColumnData::F32 {
            values: budget.fill(*v, rows)?,
            valid: None,
        },
        (ColumnType::F64, ScalarValue::F64(v)) => ColumnData::F64 {
            values: budget.fill(*v, rows)?,
            valid: None,
        },
        (ColumnType::Bool, ScalarValue::Bool(b)) => ColumnData::Bool {
            values: budget.fill(u8::from(*b), rows)?,
            valid: None,
        },
        (
            ColumnType::Utf8 | ColumnType::Json | ColumnType::Dictionary { binary: false, .. },
            ScalarValue::Utf8(s),
        ) => ColumnData::DictUtf8 {
            codes: budget.fill(1, rows)?,
            dict: vec![budget.text(s.as_bytes())?],
            nullable: false,
        },
        (
            ColumnType::Binary | ColumnType::Cbor | ColumnType::Dictionary { binary: true, .. },
            ScalarValue::Bytes(b),
        ) => ColumnData::DictBinary {
            codes: budget.fill(1, rows)?,
            dict: vec![budget.copy(b)?],
            nullable: false,
        },
        (ColumnType::Decimal128 { .. }, ScalarValue::Dec128(v)) => ColumnData::Decimal128 {
            values: budget.fill(*v, rows)?,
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
    budget: ChunkBudget<'_>,
) -> TableResult<ColumnData> {
    let (info, px, meta) = decode_imi_with_meta(bytes, budget)?;
    let science = ScienceRecords::from_metadata_with_limits(&info, &meta, budget.metadata_limits())
        .map_err(|e| at!(from_imij(e)))?;
    let cal = science.calibration.first();

    match field.col_type() {
        ColumnType::U8 => {
            if px.len() < rows {
                return Err(at!(TableError::Corrupt("short u8 chunk".into())));
            }
            let values = budget.copy(&px[..rows])?;
            let valid = cal_validity_u(budget, &values, cal, u64::from)?;
            Ok(ColumnData::U8 { values, valid })
        }
        ColumnType::U16 => {
            let values = read_values(&px, rows, budget, u16::from_le_bytes)?;
            let valid = cal_validity_u(budget, &values, cal, u64::from)?;
            Ok(ColumnData::U16 { values, valid })
        }
        ColumnType::U32 => {
            let values = read_values(&px, rows, budget, u32::from_le_bytes)?;
            let valid = cal_validity_u(budget, &values, cal, u64::from)?;
            Ok(ColumnData::U32 { values, valid })
        }
        ColumnType::U64 => {
            let values = read_values(&px, rows, budget, u64::from_le_bytes)?;
            let valid = cal_validity_u(budget, &values, cal, |v| v)?;
            Ok(ColumnData::U64 { values, valid })
        }
        ColumnType::I8 => {
            if px.len() < rows {
                return Err(at!(TableError::Corrupt("short i8 chunk".into())));
            }
            let values: Vec<i8> = budget.map(rows, &px[..rows], |&b| b as i8)?;
            let valid = cal_validity_i(budget, &values, cal, i64::from)?;
            Ok(ColumnData::I8 { values, valid })
        }
        ColumnType::I16 => {
            let values = read_values(&px, rows, budget, i16::from_le_bytes)?;
            let valid = cal_validity_i(budget, &values, cal, i64::from)?;
            Ok(ColumnData::I16 { values, valid })
        }
        ColumnType::I32 | ColumnType::Date32 => {
            let values = read_values(&px, rows, budget, i32::from_le_bytes)?;
            let valid = cal_validity_i(budget, &values, cal, i64::from)?;
            Ok(ColumnData::I32 { values, valid })
        }
        ColumnType::I64
        | ColumnType::Timestamp { .. }
        | ColumnType::Time64 { .. }
        | ColumnType::Duration { .. }
        | ColumnType::Decimal64 { .. } => {
            let values = read_values(&px, rows, budget, i64::from_le_bytes)?;
            let valid = cal_validity_i(budget, &values, cal, |v| v)?;
            Ok(ColumnData::I64 { values, valid })
        }
        ColumnType::F16 => {
            let bits = read_values(&px, rows, budget, u16::from_le_bytes)?;
            let valid = cal
                .map(|c| -> TableResult<Validity> {
                    let mut v = reserved(rows)?;
                    let mut any_null = false;
                    for (i, &b) in bits.iter().enumerate() {
                        if i % 4096 == 0 {
                            budget.check()?;
                        }
                        let missing = c.is_missing_f16_bits(b);
                        any_null |= missing;
                        v.push(u8::from(!missing));
                    }
                    Ok(any_null.then_some(v))
                })
                .transpose()?
                .flatten();
            Ok(ColumnData::F16 { bits, valid })
        }
        ColumnType::F32 => {
            let values = read_values(&px, rows, budget, f32::from_le_bytes)?;
            let valid = cal
                .map(|c| -> TableResult<Validity> {
                    let mut v = reserved(rows)?;
                    let mut any_null = false;
                    for (i, &x) in values.iter().enumerate() {
                        if i % 4096 == 0 {
                            budget.check()?;
                        }
                        let missing = c.is_missing_f32_bits(x.to_bits());
                        any_null |= missing;
                        v.push(u8::from(!missing));
                    }
                    Ok(any_null.then_some(v))
                })
                .transpose()?
                .flatten();
            Ok(ColumnData::F32 { values, valid })
        }
        ColumnType::F64 => {
            let values = read_values(&px, rows, budget, f64::from_le_bytes)?;
            let valid = cal
                .map(|c| -> TableResult<Validity> {
                    let mut v = reserved(rows)?;
                    let mut any_null = false;
                    for (i, &x) in values.iter().enumerate() {
                        if i % 4096 == 0 {
                            budget.check()?;
                        }
                        let missing = c.is_missing_f64_bits(x.to_bits());
                        any_null |= missing;
                        v.push(u8::from(!missing));
                    }
                    Ok(any_null.then_some(v))
                })
                .transpose()?
                .flatten();
            Ok(ColumnData::F64 { values, valid })
        }
        ColumnType::Bool => {
            if px.len() < rows {
                return Err(at!(TableError::Corrupt("short bool chunk".into())));
            }
            let mut values = reserved(rows)?;
            let mut valid_v = reserved(rows)?;
            let mut any_null = false;
            for (i, &b) in px[..rows].iter().enumerate() {
                if i % 4096 == 0 {
                    budget.check()?;
                }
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
            let need = extent(rows, 16)?;
            if px.len() < need {
                return Err(at!(TableError::Corrupt("short uuid chunk".into())));
            }
            Ok(ColumnData::FixedBinary {
                len: 16,
                data: budget.copy(&px[..need])?,
                valid: None,
            })
        }
        ColumnType::FixedBinary { len } => {
            let need = extent(rows, *len as usize)?;
            if px.len() < need {
                return Err(at!(TableError::Corrupt("short fixed_bin chunk".into())));
            }
            Ok(ColumnData::FixedBinary {
                len: *len,
                data: budget.copy(&px[..need])?,
                valid: None,
            })
        }
        ColumnType::FixedSizeList { item, len } => {
            let need = extent(rows, extent(item.byte_width(), *len as usize)?)?;
            if px.len() < need {
                return Err(at!(TableError::Corrupt("short fixed_list chunk".into())));
            }
            Ok(ColumnData::FixedSizeList {
                item: *item,
                len: *len,
                data: budget.copy(&px[..need])?,
                valid: None,
            })
        }
        other => Err(at!(TableError::Corrupt(format!(
            "ImiScalar invalid for column type {other:?}"
        )))),
    }
}

fn cal_validity_u<T: Copy>(
    budget: ChunkBudget<'_>,
    values: &[T],
    cal: Option<&ChannelCalibration>,
    to_u64: impl Fn(T) -> u64,
) -> TableResult<Validity> {
    let Some(c) = cal else {
        return Ok(None);
    };
    let mut valid = reserved(values.len())?;
    let mut any_null = false;
    for (i, &x) in values.iter().enumerate() {
        if i % 4096 == 0 {
            budget.check()?;
        }
        let missing = c.is_missing_u64(to_u64(x));
        any_null |= missing;
        valid.push(u8::from(!missing));
    }
    Ok(any_null.then_some(valid))
}

fn cal_validity_i<T: Copy>(
    budget: ChunkBudget<'_>,
    values: &[T],
    cal: Option<&ChannelCalibration>,
    to_i64: impl Fn(T) -> i64,
) -> TableResult<Validity> {
    let Some(c) = cal else {
        return Ok(None);
    };
    let mut valid = reserved(values.len())?;
    let mut any_null = false;
    for (i, &x) in values.iter().enumerate() {
        if i % 4096 == 0 {
            budget.check()?;
        }
        let missing = c.is_missing_i64(to_i64(x));
        any_null |= missing;
        valid.push(u8::from(!missing));
    }
    Ok(any_null.then_some(valid))
}

fn decode_catg_dict_chunk(
    field: &Field,
    rows: usize,
    bytes: &[u8],
    budget: ChunkBudget<'_>,
) -> TableResult<ColumnData> {
    let (info, px, meta) = decode_imi_with_meta(bytes, budget)?;
    let science = ScienceRecords::from_metadata_with_limits(&info, &meta, budget.metadata_limits())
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
            budget.map(rows, px[..rows].iter().copied(), u32::from)?
        }
        SampleType::U16 => budget.map(
            rows,
            px.get(..extent(rows, 2)?)
                .ok_or_else(|| at!(TableError::Corrupt("short u16 dict codes".into())))?
                .as_chunks::<2>()
                .0
                .iter()
                .copied(),
            |v| u32::from(u16::from_le_bytes(v)),
        )?,
        SampleType::U32 => read_values(&px, rows, budget, u32::from_le_bytes)?,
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
        let mut dict = reserved(cats.len())?;
        for c in cats {
            budget.check()?;
            if let Some(raw) = &c.raw_name {
                dict.push(budget.copy(raw)?);
            } else if let Some(s) = &c.name {
                dict.push(budget.copy(s.as_bytes())?);
            } else {
                dict.push(Vec::new());
            }
        }
        for (i, &code) in codes.iter().enumerate() {
            if i % 4096 == 0 {
                budget.check()?;
            }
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
        let mut dict = reserved(cats.len())?;
        for c in cats {
            budget.check()?;
            if let Some(s) = &c.name {
                dict.push(budget.text(s.as_bytes())?);
            } else if let Some(raw) = &c.raw_name {
                dict.push(budget.text(raw)?);
            } else {
                dict.push(String::new());
            }
        }
        for (i, &code) in codes.iter().enumerate() {
            if i % 4096 == 0 {
                budget.check()?;
            }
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
    budget: ChunkBudget<'_>,
) -> TableResult<ColumnData> {
    let mut session = budget.session(bytes.len());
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
    let mut offsets = reserved(rows.checked_add(1).ok_or_else(too_large)?)?;
    offsets.push(0u64);
    let mut valid_v = reserved(rows)?;
    let mut any_null = false;
    let mut cursor = 0u64;
    if is_u64 {
        let lens = read_values(p0.data(), rows, budget, u64::from_le_bytes)?;
        for (i, l) in lens.into_iter().enumerate() {
            if i % 4096 == 0 {
                budget.check()?;
            }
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
        let lens = read_values(p0.data(), rows, budget, u32::from_le_bytes)?;
        for (i, l) in lens.into_iter().enumerate() {
            if i % 4096 == 0 {
                budget.check()?;
            }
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
    let data = budget.map(
        p1.data()[..total_bytes].len(),
        p1.data()[..total_bytes].iter().copied(),
        |byte| byte,
    )?;
    let is_utf8 = matches!(field.col_type(), ColumnType::Utf8 | ColumnType::Json);
    if is_utf8 {
        // Validate bounded portions of the concatenated stream while honoring
        // a codepoint crossing a portion boundary.
        let corrupt_utf8 = || at!(TableError::Corrupt("invalid UTF-8 in varbyte plane".into()));
        let mut remaining = data.as_slice();
        while remaining.len() > 16 * 1024 {
            budget.check()?;
            let consumed = match std::str::from_utf8(&remaining[..16 * 1024]) {
                Ok(text) => text.len(),
                Err(error) if error.error_len().is_none() => error.valid_up_to(),
                Err(_) => return Err(corrupt_utf8()),
            };
            remaining = &remaining[consumed..];
        }
        std::str::from_utf8(remaining).map_err(|_| corrupt_utf8())?;
        for (i, &off) in offsets[1..rows].iter().enumerate() {
            if i % 4096 == 0 {
                budget.check()?;
            }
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
    budget: ChunkBudget<'_>,
) -> TableResult<ColumnData> {
    let mut session = budget.session(bytes.len());
    let planar = decode_planar_with_session(bytes, &mut session).map_err(|e| at!(from_imij(e)))?;
    if planar.planes().len() != 2 {
        return Err(at!(TableError::Corrupt(
            "ImiPlanarMasked requires 2 planes".into()
        )));
    }
    let p0 = planar.planes()[0].data();
    let p1 = planar.planes()[1].data();
    let need = extent(rows, fixed_width(field.col_type())?.unwrap_or(1))?;
    let p0 = p0
        .get(..need)
        .ok_or_else(|| at!(TableError::Corrupt("short masked data plane".into())))?;
    let p1_spec = planar.info().planes()[1];
    let (p1_w, _p1_h) = planar.info().plane_dimensions(1).unwrap();

    // Extract per-row validity mask.
    let valid_v: Vec<u8> = match field.col_type() {
        ColumnType::Uuid | ColumnType::FixedBinary { .. } | ColumnType::FixedSizeList { .. } => {
            let stride = p1_w as usize;
            if p1.len() < extent(rows, stride)? {
                return Err(at!(TableError::Corrupt("short fixed mask plane".into())));
            }
            if p1_spec.hx() > 1 {
                budget.map(rows, &p1[..rows], |&b| u8::from(b != 0))?
            } else {
                budget.map(rows, 0..rows, |r| u8::from(p1[r * stride] != 0))?
            }
        }
        _ => {
            if p1.len() < rows {
                return Err(at!(TableError::Corrupt("short mask plane".into())));
            }
            budget.map(rows, &p1[..rows], |&b| u8::from(b != 0))?
        }
    };
    let valid = Some(valid_v);

    match field.col_type() {
        ColumnType::U8 => Ok(ColumnData::U8 {
            values: budget.copy(&p0[..rows])?,
            valid,
        }),
        ColumnType::U16 => Ok(ColumnData::U16 {
            values: read_values(p0, rows, budget, u16::from_le_bytes)?,
            valid,
        }),
        ColumnType::U32 => Ok(ColumnData::U32 {
            values: read_values(p0, rows, budget, u32::from_le_bytes)?,
            valid,
        }),
        ColumnType::U64 => Ok(ColumnData::U64 {
            values: read_values(p0, rows, budget, u64::from_le_bytes)?,
            valid,
        }),
        ColumnType::I8 => Ok(ColumnData::I8 {
            values: budget.map(rows, &p0[..rows], |&b| b as i8)?,
            valid,
        }),
        ColumnType::I16 => Ok(ColumnData::I16 {
            values: read_values(p0, rows, budget, i16::from_le_bytes)?,
            valid,
        }),
        ColumnType::I32 | ColumnType::Date32 => Ok(ColumnData::I32 {
            values: read_values(p0, rows, budget, i32::from_le_bytes)?,
            valid,
        }),
        ColumnType::I64
        | ColumnType::Timestamp { .. }
        | ColumnType::Time64 { .. }
        | ColumnType::Duration { .. }
        | ColumnType::Decimal64 { .. } => Ok(ColumnData::I64 {
            values: read_values(p0, rows, budget, i64::from_le_bytes)?,
            valid,
        }),
        ColumnType::F16 => Ok(ColumnData::F16 {
            bits: read_values(p0, rows, budget, u16::from_le_bytes)?,
            valid,
        }),
        ColumnType::F32 => Ok(ColumnData::F32 {
            values: read_values(p0, rows, budget, f32::from_le_bytes)?,
            valid,
        }),
        ColumnType::F64 => Ok(ColumnData::F64 {
            values: read_values(p0, rows, budget, f64::from_le_bytes)?,
            valid,
        }),
        ColumnType::Bool => Ok(ColumnData::Bool {
            values: budget.map(rows, &p0[..rows], |&b| u8::from(b != 0))?,
            valid,
        }),
        ColumnType::Uuid => Ok(ColumnData::FixedBinary {
            len: 16,
            data: budget.copy(p0)?,
            valid,
        }),
        ColumnType::FixedBinary { len } => Ok(ColumnData::FixedBinary {
            len: *len,
            data: budget.copy(p0)?,
            valid,
        }),
        ColumnType::FixedSizeList { item, len } => Ok(ColumnData::FixedSizeList {
            item: *item,
            len: *len,
            data: budget.map(
                p0[..extent(rows, extent(item.byte_width(), *len as usize)?)?].len(),
                p0[..extent(rows, extent(item.byte_width(), *len as usize)?)?]
                    .iter()
                    .copied(),
                |byte| byte,
            )?,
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
    budget: ChunkBudget<'_>,
) -> TableResult<ColumnData> {
    let mut session = budget.session(bytes.len());
    let planar = decode_planar_with_session(bytes, &mut session).map_err(|e| at!(from_imij(e)))?;
    let nplanes = planar.planes().len();
    if nplanes != 2 && nplanes != 3 {
        return Err(at!(TableError::Corrupt(
            "ImiPlanarDec128 requires 2 or 3 planes".into()
        )));
    }
    let lo = read_values(planar.planes()[0].data(), rows, budget, u64::from_le_bytes)?;
    let hi = read_values(planar.planes()[1].data(), rows, budget, i64::from_le_bytes)?;
    let mut values = reserved(rows)?;
    for i in 0..rows {
        if i % 4096 == 0 {
            budget.check()?;
        }
        let v = (i128::from(hi[i]) << 64) | i128::from(lo[i]);
        values.push(v);
    }
    let valid = if nplanes == 3 {
        let m = planar.planes()[2].data();
        if m.len() < rows {
            return Err(at!(TableError::Corrupt("short dec128 mask plane".into())));
        }
        Some(budget.map(rows, &m[..rows], |&b| u8::from(b != 0))?)
    } else {
        None
    };
    Ok(ColumnData::Decimal128 { values, valid })
}

fn read_values<T, const N: usize>(
    px: &[u8],
    rows: usize,
    budget: ChunkBudget<'_>,
    decode: impl Fn([u8; N]) -> T,
) -> TableResult<Vec<T>> {
    let raw = px
        .get(..extent(rows, N)?)
        .ok_or_else(|| at!(TableError::Corrupt("short numeric column".into())))?;
    budget.map(rows, raw.as_chunks::<N>().0.iter().copied(), decode)
}
