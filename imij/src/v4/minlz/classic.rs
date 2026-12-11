// Pure-safe (`#![forbid(unsafe_code)]`) MinLZ classic block decoder.
// Two-loop structure mirroring upstream `block/decode.rs` without raw pointers.

use super::{Error, MIN_COPY2_OFFSET, MIN_COPY3_OFFSET};

#[inline(always)]
fn read_u16_le(src: &[u8], s: usize) -> u16 {
    u16::from_le_bytes([src[s], src[s + 1]])
}

#[inline(always)]
fn read_u32_le(src: &[u8], s: usize) -> u32 {
    u32::from_le_bytes([src[s], src[s + 1], src[s + 2], src[s + 3]])
}

#[inline(always)]
fn forward_copy(dst: &mut [u8], d: usize, offset: usize, length: usize) {
    debug_assert!(offset > 0 && d >= offset && d + length <= dst.len());
    if offset >= length {
        dst.copy_within(d - offset..d - offset + length, d);
        return;
    }
    if offset == 1 {
        let b = dst[d - 1];
        dst[d..d + length].fill(b);
        return;
    }
    if length >= 64 || offset >= 16 {
        let mut done = 0usize;
        while done < length {
            let n = (offset + done).min(length - done);
            dst.copy_within(d - offset..d - offset + n, d + done);
            done += n;
        }
        return;
    }
    let src_start = d - offset;
    for i in 0..length {
        dst[d + i] = dst[src_start + i];
    }
}

pub(super) fn decode_classic(dst: &mut [u8], src: &[u8]) -> Result<(), Error> {
    let dlen = dst.len();
    let src_len = src.len();
    let mut d: usize = 0;
    let mut s: usize = 0;
    let mut offset: usize = 1;

    // Fast loop: invariant `s + 16 <= src_len`.
    if src_len >= 16 {
        let fast_limit = src_len - 16;
        while s <= fast_limit {
            let tag = src[s];
            let length: usize;
            match tag & 0x03 {
                0 => {
                    let v = tag;
                    let x = v >> 3;
                    length = if x < 29 {
                        s += 1;
                        usize::from(x) + 1
                    } else if x == 29 {
                        let n = usize::from(src[s + 1]);
                        s += 2;
                        30 + n
                    } else if x == 30 {
                        let n = usize::from(read_u16_le(src, s + 1));
                        s += 3;
                        30 + n
                    } else {
                        let n = (read_u32_le(src, s) >> 8) as usize;
                        s += 4;
                        30 + n
                    };
                    if v & 4 == 0 {
                        if length <= 16 && src_len - s >= 16 && dlen - d >= 16 {
                            let chunk: [u8; 16] = src[s..s + 16].try_into().unwrap();
                            dst[d..d + 16].copy_from_slice(&chunk);
                        } else {
                            if length > dlen - d || length > src_len - s {
                                return Err(Error::Corrupt("literal length out of bounds"));
                            }
                            dst[d..d + length].copy_from_slice(&src[s..s + length]);
                        }
                        d += length;
                        s += length;
                        continue;
                    }
                }
                1 => {
                    let lo16 = read_u16_le(src, s);
                    let len_field = usize::from((lo16 >> 2) & 15);
                    offset = usize::from(lo16 >> 6) + 1;
                    if len_field == 15 {
                        length = usize::from(src[s + 2]) + 18;
                        s += 3;
                    } else {
                        length = len_field + 4;
                        s += 2;
                    }
                }
                2 => {
                    let raw = usize::from(tag >> 2);
                    offset = usize::from(read_u16_le(src, s + 1));
                    length = if raw <= 60 {
                        s += 3;
                        raw + 4
                    } else if raw == 61 {
                        let n = usize::from(src[s + 3]);
                        s += 4;
                        n + 64
                    } else if raw == 62 {
                        let n = usize::from(read_u16_le(src, s + 3));
                        s += 5;
                        n + 64
                    } else {
                        let n = (read_u32_le(src, s + 2) >> 8) as usize;
                        s += 6;
                        n + 64
                    };
                    offset += MIN_COPY2_OFFSET;
                }
                _ => {
                    let val = read_u32_le(src, s);
                    let is_copy3 = (val & 4) != 0;
                    let mut lit_len = ((val >> 3) & 3) as usize;
                    if !is_copy3 {
                        length = 4 + (((val >> 5) & 7) as usize);
                        offset = ((val >> 8) & 0xffff) as usize + MIN_COPY2_OFFSET;
                        s += 3;
                        lit_len += 1;
                    } else {
                        let length_tmp = (val >> 5) & 63;
                        offset = (val >> 11) as usize + MIN_COPY3_OFFSET;
                        length = if length_tmp <= 60 {
                            s += 4;
                            length_tmp as usize + 4
                        } else if length_tmp == 61 {
                            let n = usize::from(src[s + 4]);
                            s += 5;
                            n + 64
                        } else if length_tmp == 62 {
                            let n = usize::from(read_u16_le(src, s + 4));
                            s += 6;
                            n + 64
                        } else {
                            let n = (read_u32_le(src, s + 3) >> 8) as usize;
                            s += 7;
                            n + 64
                        };
                    }
                    if lit_len > 0 {
                        if dlen - d < 4 {
                            return Err(Error::Corrupt("truncated output tail"));
                        }
                        let c4: [u8; 4] = src[s..s + 4].try_into().unwrap();
                        dst[d..d + 4].copy_from_slice(&c4);
                        s += lit_len;
                        d += lit_len;
                    }
                }
            }

            if length <= 16 && offset >= 16 && d >= offset && dlen - d >= 16 {
                let c16: [u8; 16] = dst[d - offset..d - offset + 16].try_into().unwrap();
                dst[d..d + 16].copy_from_slice(&c16);
            } else {
                if d < offset || length > dlen - d {
                    return Err(Error::Corrupt("match copy out of bounds"));
                }
                forward_copy(dst, d, offset, length);
            }
            d += length;
        }
    }

    // Bounds-checked tail loop for the last <= 15 source bytes.
    while s < src_len {
        let tag = src[s];
        let length: usize;
        match tag & 0x03 {
            0 => {
                let v = tag;
                let x = v >> 3;
                length = if x < 29 {
                    s += 1;
                    usize::from(x) + 1
                } else if x == 29 {
                    s += 2;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    usize::from(src[s - 1]) + 30
                } else if x == 30 {
                    s += 3;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    (usize::from(src[s - 2]) | (usize::from(src[s - 1]) << 8)) + 30
                } else {
                    s += 4;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    (usize::from(src[s - 3])
                        | (usize::from(src[s - 2]) << 8)
                        | (usize::from(src[s - 1]) << 16))
                        + 30
                };
                if v & 4 == 0 {
                    if length > dlen - d || length > src_len - s {
                        return Err(Error::Corrupt("literal length out of bounds"));
                    }
                    dst[d..d + length].copy_from_slice(&src[s..s + length]);
                    d += length;
                    s += length;
                    continue;
                }
            }
            1 => {
                s += 2;
                if s > src_len {
                    return Err(Error::Corrupt("truncated input"));
                }
                let lo16 = u32::from(src[s - 2]) | (u32::from(src[s - 1]) << 8);
                let len_field = usize::from((src[s - 2] >> 2) & 15);
                offset = ((lo16 >> 6) as usize) + 1;
                if len_field == 15 {
                    s += 1;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    length = usize::from(src[s - 1]) + 18;
                } else {
                    length = len_field + 4;
                }
            }
            2 => {
                s += 3;
                if s > src_len {
                    return Err(Error::Corrupt("truncated input"));
                }
                let raw = usize::from(src[s - 3] >> 2);
                offset = usize::from(src[s - 2]) | (usize::from(src[s - 1]) << 8);
                length = if raw <= 60 {
                    raw + 4
                } else if raw == 61 {
                    s += 1;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    usize::from(src[s - 1]) + 64
                } else if raw == 62 {
                    s += 2;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    (usize::from(src[s - 2]) | (usize::from(src[s - 1]) << 8)) + 64
                } else {
                    s += 3;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    (usize::from(src[s - 3])
                        | (usize::from(src[s - 2]) << 8)
                        | (usize::from(src[s - 1]) << 16))
                        + 64
                };
                offset += MIN_COPY2_OFFSET;
            }
            _ => {
                s += 4;
                if s > src_len {
                    return Err(Error::Corrupt("truncated input"));
                }
                let val = u32::from(src[s - 4])
                    | (u32::from(src[s - 3]) << 8)
                    | (u32::from(src[s - 2]) << 16)
                    | (u32::from(src[s - 1]) << 24);
                let is_copy3 = (val & 4) != 0;
                let mut lit_len = ((val >> 3) & 3) as usize;
                if !is_copy3 {
                    length = 4 + (((val >> 5) & 7) as usize);
                    offset = ((val >> 8) & 0xffff) as usize + MIN_COPY2_OFFSET;
                    s -= 1;
                    lit_len += 1;
                } else {
                    let length_tmp = (val >> 5) & 63;
                    offset = (val >> 11) as usize + MIN_COPY3_OFFSET;
                    length = if length_tmp <= 60 {
                        length_tmp as usize + 4
                    } else if length_tmp == 61 {
                        s += 1;
                        if s > src_len {
                            return Err(Error::Corrupt("truncated input"));
                        }
                        usize::from(src[s - 1]) + 64
                    } else if length_tmp == 62 {
                        s += 2;
                        if s > src_len {
                            return Err(Error::Corrupt("truncated input"));
                        }
                        (usize::from(src[s - 2]) | (usize::from(src[s - 1]) << 8)) + 64
                    } else {
                        s += 3;
                        if s > src_len {
                            return Err(Error::Corrupt("truncated input"));
                        }
                        (usize::from(src[s - 3])
                            | (usize::from(src[s - 2]) << 8)
                            | (usize::from(src[s - 1]) << 16))
                            + 64
                    };
                }
                if lit_len > 0 {
                    if lit_len > dlen - d || s + lit_len > src_len {
                        return Err(Error::Corrupt("literal length out of bounds"));
                    }
                    dst[d..d + lit_len].copy_from_slice(&src[s..s + lit_len]);
                    d += lit_len;
                    s += lit_len;
                }
            }
        }
        if offset == 0 || d < offset || length > dlen - d {
            return Err(Error::Corrupt("match offset out of bounds"));
        }
        forward_copy(dst, d, offset, length);
        d += length;
    }

    if d != dlen {
        return Err(Error::Corrupt("output length mismatch"));
    }
    Ok(())
}
