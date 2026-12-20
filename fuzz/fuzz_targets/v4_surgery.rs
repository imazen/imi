// V4 file surgery shared by the fast-LZ seed tool and `fast_lz_roundtrip`:
// split DATA into framed objects, rewrite stripe-unit groups, reassemble with
// recomputed TILE_END extents. Inputs are files our own encoder just wrote,
// so malformed structure panics (harness bug, not a decoder finding).

pub fn read_varint(b: &[u8], p: &mut usize) -> u64 {
    let (mut out, mut shift) = (0u64, 0);
    loop {
        let c = b[*p];
        *p += 1;
        out |= u64::from(c & 0x7f) << shift;
        if c & 0x80 == 0 {
            return out;
        }
        shift += 7;
    }
}

pub fn push_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

pub fn data_chunk(file: &[u8]) -> (usize, usize, usize) {
    let mut i = 10;
    loop {
        if &file[i..i + 4] == b"DATA" {
            let mut p = i + 4;
            let n = read_varint(file, &mut p) as usize;
            if n > 0 && p + n - 1 <= file.len() {
                return (i, p, p + n - 1);
            }
        }
        i += 1;
    }
}

/// `(setup, [(kind, body)])`.
pub fn split(payload: &[u8]) -> (Vec<u8>, Vec<(u64, Vec<u8>)>) {
    let mut p = 0;
    let n = read_varint(payload, &mut p) as usize;
    let setup = payload[p..p + n].to_vec();
    p += n;
    match read_varint(payload, &mut p) {
        0 | 1 => {}
        2 => {
            let n = read_varint(payload, &mut p) as usize;
            p += n;
        }
        t => panic!("directory prefix {t}"),
    }
    let mut objs = Vec::new();
    while p < payload.len() {
        let kind = read_varint(payload, &mut p);
        let len = read_varint(payload, &mut p) as usize;
        objs.push((kind, payload[p..p + len].to_vec()));
        p += len;
    }
    (setup, objs)
}

pub fn assemble(setup: &[u8], objs: &[(u64, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    push_varint(&mut out, setup.len() as u64);
    out.extend_from_slice(setup);
    push_varint(&mut out, 0);
    let base = out.len();
    let (mut start, mut children) = (0usize, 0u64);
    for (kind, body) in objs {
        let off = out.len() - base;
        let body = if *kind == 67 {
            let mut q = 0;
            let id = read_varint(body, &mut q);
            let mut b = Vec::new();
            push_varint(&mut b, id);
            push_varint(&mut b, (off - start) as u64);
            push_varint(&mut b, children);
            b
        } else {
            if *kind == 65 {
                start = off;
                children = 0;
            } else {
                children += 1;
            }
            body.clone()
        };
        push_varint(&mut out, *kind);
        push_varint(&mut out, body.len() as u64);
        out.extend_from_slice(&body);
    }
    out
}

/// Reads the V4 numeric model's `stripe_rows` from the DATA setup block.
pub fn stripe_rows(file: &[u8]) -> usize {
    let (_, ps, pe) = data_chunk(file);
    let (setup, _) = split(&file[ps..pe]);
    let mut p = 0;
    for _ in 0..3 {
        read_varint(&setup, &mut p);
    }
    p += 1; // object integrity byte
    let _present = read_varint(&setup, &mut p);
    p += 1; // lanes byte
    read_varint(&setup, &mut p) as usize
}

/// Rewrites every stripe unit with `recode(filter, raw) -> (codec, stream)`;
/// returns a bare (integrity None) file.
pub fn recode(file: &[u8], mut f: impl FnMut(u8, &[u8]) -> (u8, Vec<u8>)) -> Vec<u8> {
    let (start, ps, pe) = data_chunk(file);
    let (mut setup, mut objs) = split(&file[ps..pe]);
    let mut p = 0;
    for _ in 0..3 {
        read_varint(&setup, &mut p);
    }
    assert_eq!(setup[p], 1, "per-object integrity expected");
    setup[p] = 0;
    let mut buf = vec![0u8; 4 << 20];
    let mut dec = misa77::Decompressor::new();
    let mut minlz = imij::__fuzz::minlz::Decoder::new();
    for (kind, body) in &mut objs {
        body.truncate(body.len() - 16);
        if *kind != 59 {
            continue;
        }
        let mut q = 0;
        let id = read_varint(body, &mut q);
        let (filter, codec, stream) = (
            body[q] >> 3,
            match body[q] & 7 {
                4 => 0,
                3 => 1,
                _ => panic!(),
            },
            &body[q + 1..],
        );
        assert!(matches!(codec, 0 | 1), "unknown fast-LZ codec {codec}");
        let raw_len = if codec == 0 {
            dec.decompress(stream, &mut buf, misa77::Unstoppable)
                .unwrap()
                .output_written
        } else {
            minlz.decode_into(&mut buf, stream).unwrap()
        };
        let (c, s) = f(filter, &buf[..raw_len]);
        let mut nb = Vec::new();
        push_varint(&mut nb, id);
        nb.push((filter << 3) | if c == 0 { 4 } else { 3 });
        nb.extend_from_slice(&s);
        *body = nb;
    }
    let payload = assemble(&setup, &objs);
    let mut out = file[..start].to_vec();
    out.extend_from_slice(b"DATA");
    push_varint(&mut out, payload.len() as u64 + 1);
    out.extend_from_slice(&payload);
    out
}

pub fn force_filter_zero(file: &[u8]) -> Vec<u8> {
    let (start, ps, pe) = data_chunk(file);
    let (setup, mut objs) = split(&file[ps..pe]);
    for (kind, body) in &mut objs {
        if *kind == 59 {
            let mut q = 0;
            read_varint(body, &mut q);
            body[q] &= 7;
        }
    }
    let payload = assemble(&setup, &objs);
    let mut out = file[..start].to_vec();
    out.extend_from_slice(b"DATA");
    push_varint(&mut out, payload.len() as u64 + 1);
    out.extend_from_slice(&payload);
    out
}
