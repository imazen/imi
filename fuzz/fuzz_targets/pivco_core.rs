// `pivco` target: PivCo Huffman blocks (the literal coder of MinLZ SIMD
// blocks) at the table level, through `imij::__fuzz::pivco`.
//
// Input: `mode u8 · nmut u8 · nmut × (pos u16le · op u8) · [lens] · symbols`
// - mode % 4 == 0: all 256 lengths 8 (a flat depth-8 node: the decoder's
//   OP_COPY plan, which MinLZ encoders never emit for real literals);
// - mode % 4 == 1: Huffman lengths of the symbol histogram;
// - mode % 4 == 2: 128 bytes of nibble lengths from the input (a table is
//   built only when they form a complete prefix code; symbols are mapped
//   onto coded symbols);
// - mode % 4 == 3: a skewed two-level code (one short symbol, the rest long).
// The block (1..=65535 symbols) is encoded with imij's PivCo encoder and
// decoded on every tier (auto, scalar, AVX2, AVX-512 / NEON): each must
// reproduce the symbols. Then the mutations are applied to the encoded
// block and every tier must agree on success and bytes. Zero tolerance.

use imij::__fuzz::pivco::{MAX_BLOCK_SIZE, Table, decode, encode, huffman_lengths, table, tiers};

/// Decodes `n` symbols on every tier; all must agree. Returns the outcome.
pub fn all_tiers(enc: &[u8], t: &Table, n: usize) -> Result<Vec<u8>, ()> {
    let mut first: Option<Result<Vec<u8>, ()>> = None;
    for tier in tiers() {
        let mut dst = vec![0xa5u8; n];
        let got = decode(&mut dst, enc, t, tier).map(|()| dst).map_err(|_| ());
        match &first {
            None => first = Some(got),
            Some(f) => assert!(
                *f == got,
                "PivCo tier {tier:?} differs: {:?} vs {:?}",
                got.as_ref().map(Vec::len),
                f.as_ref().map(Vec::len)
            ),
        }
    }
    first.expect("at least one tier")
}

pub fn run(data: &[u8]) {
    if data.len() < 3 {
        return;
    }
    let mode = data[0] % 4;
    let nmut = (data[1] % 6) as usize;
    let mut rest = &data[2..];
    if rest.len() < nmut * 3 {
        return;
    }
    let (muts, r) = rest.split_at(nmut * 3);
    rest = r;

    let mut lens = [0u8; 256];
    let symbols: Vec<u8>;
    match mode {
        0 => {
            lens = [8; 256];
            symbols = rest.to_vec();
        }
        1 => {
            let mut hist = [0u64; 256];
            for &b in rest {
                hist[b as usize] += 1;
            }
            if rest.is_empty() || !huffman_lengths(&hist, &mut lens) {
                return;
            }
            symbols = rest.to_vec();
        }
        2 => {
            if rest.len() < 128 {
                return;
            }
            for (i, &b) in rest[..128].iter().enumerate() {
                lens[2 * i] = b & 15;
                lens[2 * i + 1] = b >> 4;
            }
            let coded: Vec<u8> = (0..=255u8).filter(|&s| lens[s as usize] != 0).collect();
            if coded.is_empty() {
                return;
            }
            symbols = rest[128..]
                .iter()
                .map(|&b| coded[b as usize % coded.len()])
                .collect();
        }
        _ => {
            // Symbol 0 at length 1, symbols 1..=255 filling the other half:
            // 2 at length 8 and 253 at length 9 (Kraft sum exactly 1).
            lens[0] = 1;
            for (s, l) in lens.iter_mut().enumerate().skip(1) {
                *l = if s <= 2 { 8 } else { 9 };
            }
            symbols = rest.to_vec();
        }
    }
    if symbols.is_empty() || symbols.len() > MAX_BLOCK_SIZE {
        return;
    }
    let Ok(t) = table(&lens) else {
        return;
    };
    let Ok(mut enc) = encode(&symbols, &t) else {
        return;
    };
    let got = all_tiers(&enc, &t, symbols.len());
    assert!(got == Ok(symbols.clone()), "PivCo round trip failed");

    if nmut == 0 {
        return;
    }
    for m in muts.as_chunks::<3>().0 {
        let pos = u16::from_le_bytes([m[0], m[1]]) as usize;
        let op = m[2];
        if enc.is_empty() {
            break;
        }
        let at = pos % enc.len();
        match op & 3 {
            0 => enc[at] ^= 1 << ((op >> 2) & 7),
            1 => enc[at] = op,
            2 => enc.truncate(at),
            _ => enc.insert(at, op),
        }
    }
    // Same symbol count and one fewer/more: exact-size contract.
    for n in [symbols.len(), symbols.len() - 1, symbols.len() + 1] {
        if (1..=MAX_BLOCK_SIZE).contains(&n) {
            let _ = all_tiers(&enc, &t, n);
        }
    }
}
