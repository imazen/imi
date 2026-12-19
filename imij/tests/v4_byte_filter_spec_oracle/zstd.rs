//! Zstd (Zstd filter groups) clean-room decoder (SPEC_V4.md §12.2).

use crate::common::*;

// =========================================================================
// SPEC_V4.md §12.2.2 & §12.2.3: SharedZstdContext & single-segment frame
// =========================================================================

pub(crate) struct SharedDict {
    dict_bytes: Vec<u8>,
    dict_id: u32,
}

pub(crate) fn parse_shared_zstd_context(blob: &[u8]) -> Result<SharedDict, OracleErr> {
    let mut r = Cursor::new(blob);
    let flags = r.u8()?;
    if flags != 0x01 {
        return Err(corrupt("SharedZstdContext flags != 0x01"));
    }
    let dict_len = r.uvar_usize()?;
    if !(8..=MAX_SHARED_DICT).contains(&dict_len) {
        return Err(corrupt("SharedZstdContext dict_len out of range"));
    }
    let dict = r.bytes(dict_len)?;
    if r.remaining() != 0 {
        return Err(corrupt("SharedZstdContext trailing bytes"));
    }
    if dict[..4] != [0x37, 0xa4, 0x30, 0xec] {
        return Err(corrupt("SharedZstdContext bad RFC 8878 magic"));
    }
    // Validate RFC 8878 §5 formatted dictionary eagerly at setup.
    zenzstd::Decompressor::new()
        .with_dictionary_bytes(dict)
        .map_err(|_| corrupt("SharedZstdContext invalid RFC 8878 dictionary"))?;
    let dict_id = u32::from_le_bytes(dict[4..8].try_into().unwrap());
    if dict_id == 0 {
        return Err(corrupt("SharedZstdContext Dictionary_ID == 0"));
    }
    Ok(SharedDict {
        dict_bytes: dict.to_vec(),
        dict_id,
    })
}

pub(crate) fn decompress_zstd_bounded(
    frame: &[u8],
    lower: usize,
    upper: usize,
    shared: Option<&SharedDict>,
) -> Result<Vec<u8>, OracleErr> {
    let mut r = Cursor::new(frame);
    let magic = r.bytes(4)?;
    if magic != [0x28, 0xb5, 0x2f, 0xfd] {
        return Err(corrupt("bad Zstd magic"));
    }
    let d = r.u8()?;
    if (d & 0x3c) != 0x20 {
        return Err(corrupt("Zstd frame header descriptor violates §12.2.3"));
    }
    let did_flag = d & 3;
    let did_len = match did_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let mut frame_dict_id = 0u32;
    for (i, &b) in r.bytes(did_len)?.iter().enumerate() {
        frame_dict_id |= u32::from(b) << (8 * i);
    }
    if did_flag != 0 {
        if frame_dict_id == 0 {
            return Err(corrupt("Zstd dict_id_flag != 0 with dict_id == 0"));
        }
        let ctx = shared.ok_or(corrupt("Zstd dict_id_flag != 0 without SharedZstdContext"))?;
        if frame_dict_id != ctx.dict_id {
            return Err(corrupt("Zstd dict_id mismatch"));
        }
    }
    let fcs: u64 = match d >> 6 {
        0 => u64::from(r.u8()?),
        1 => u64::from(u16::from_le_bytes(r.bytes(2)?.try_into().unwrap())) + 256,
        2 => u64::from(u32::from_le_bytes(r.bytes(4)?.try_into().unwrap())),
        _ => u64::from_le_bytes(r.bytes(8)?.try_into().unwrap()),
    };
    if fcs < lower as u64 || fcs > upper as u64 || fcs > MAX_GROUP_RAW as u64 {
        return Err(corrupt("Zstd Frame_Content_Size mismatch"));
    }
    let expected = fcs as usize;
    if frame.len() > expected + expected / 256 + 96 {
        return Err(corrupt("Zstd frame exceeds envelope cap"));
    }
    let max_blk = expected.min(MAX_ZSTD_BLOCK);
    loop {
        let hdr_b = r.bytes(3)?;
        let v = u32::from_le_bytes([hdr_b[0], hdr_b[1], hdr_b[2], 0]);
        let last = (v & 1) != 0;
        let btype = (v >> 1) & 3;
        let span = (v >> 3) as usize;
        if span > max_blk || btype == 3 {
            return Err(corrupt("Zstd bad block header"));
        }
        r.bytes(if btype == 1 { 1 } else { span })?;
        if last {
            break;
        }
    }
    if r.remaining() != 0 {
        return Err(corrupt("Zstd trailing bytes after last block"));
    }

    let mut dec = if did_flag != 0 {
        let ctx = shared.unwrap();
        zenzstd::Decompressor::new()
            .with_dictionary_bytes(&ctx.dict_bytes)
            .map_err(|_| corrupt("Zstd dict load failed"))?
    } else {
        zenzstd::Decompressor::new()
    };
    let mut out = vec![0u8; expected];
    let res = dec
        .decompress(frame, &mut out, zenzstd::Unstoppable)
        .map_err(|_| corrupt("Zstd decompression failed"))?;
    if res.input_consumed() != frame.len() || res.output_written() != expected {
        return Err(corrupt("Zstd consumed/written mismatch"));
    }
    Ok(out)
}
