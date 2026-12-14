//! Variable-length string/binary, dictionary (`ImiCatgDict`), `Decimal128`,
//! and fixed-size binary/list column-chunk encoders.

use std::collections::HashMap;

use imij::science::{Category, ChannelCalibration, IntegerNodata, ScienceRecords};
use imij::{
    Channels, ImageInfo, Metadata, PlanarInfo, PlanarRole, PlaneSlice, PlaneSpec, SampleType,
    encode_planar_with_configs,
};
use whereat::at;

use super::{EncodedChunk, TableCompression, encode_scalar_imi, fold_1d, pad_mask};
use crate::error::{TableError, TableResult, from_imij};
use crate::manifest::{ChunkEncoding, ColChunkMeta, ScalarValue};
use crate::schema::{ColumnType, DictIndex, Field};

pub(super) fn encode_varbyte_or_dict_chunk<'a>(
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

pub(super) fn encode_dec128_chunk(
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
pub(super) fn encode_fixed_chunk(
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
