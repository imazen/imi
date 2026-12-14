//! The partition map of a lossy unit (SPEC 2.9): one symbol per aligned
//! 2x2 parent group ([`super::map_groups`], raster order), coded with an
//! adaptive binary range coder.
//!
//! Per group, with the context `3 class(left) + class(up)` of the groups two
//! parents to the left and above (class 0: absent or no merge, 1: 16x16,
//! 2: any other symbol): one bit "merged" (probability `any[ctx]`), and for
//! a merged group the symbol minus one in three bits, most significant
//! first, through a binary tree (node 1, then `2 node + bit`; probability
//! `tree[node][ctx]`). Tree value 7 and symbols that need an absent parent
//! are corrupt.
//!
//! The coder is LZMA's binary range coder: a 32-bit range, 12-bit
//! probabilities starting at 1/2 and adapting by 1/32 toward each coded bit,
//! one byte of renormalization whenever the range drops below 2^24. The
//! decoder starts from four bytes, big-endian, and reads zero bytes past the
//! end of the map. The encoder ends with the code value of the final
//! interval that has the most trailing zero bits and drops its leading
//! carry byte and trailing zero bytes.

use super::{PARTITIONS, map_groups};
use crate::Error;
#[cfg(feature = "encode")]
use alloc::vec::Vec;

const PROB_BITS: u32 = 12;
const PROB_ONE: u16 = 1 << PROB_BITS;
const SHIFT: u32 = 5;
const TOP: u32 = 1 << 24;

/// The adaptive probabilities of one map.
struct Model {
    /// The merged bit by context.
    any: [u16; 9],
    /// Tree nodes 1..=7 by context.
    tree: [[u16; 9]; 8],
}

impl Model {
    fn new() -> Self {
        Self {
            any: [PROB_ONE / 2; 9],
            tree: [[PROB_ONE / 2; 9]; 8],
        }
    }

    #[cfg(feature = "encode")]
    #[inline(always)]
    fn write_symbol(&mut self, e: &mut Encoder, ctx: usize, symbol: u8) {
        e.bit(&mut self.any[ctx], symbol != 0);
        if symbol != 0 {
            let mut node = 1;
            for shift in (0..3).rev() {
                let bit = (symbol - 1) >> shift & 1 != 0;
                e.bit(&mut self.tree[node][ctx], bit);
                node = node * 2 + usize::from(bit);
            }
        }
    }

    #[inline(always)]
    fn read_symbol(&mut self, d: &mut Decoder<'_>, ctx: usize) -> Result<u8, Error> {
        if !d.bit(&mut self.any[ctx]) {
            return Ok(0);
        }
        let mut node = 1;
        for _ in 0..3 {
            node = node * 2 + usize::from(d.bit(&mut self.tree[node][ctx]));
        }
        if node == 15 {
            return Err(Error::Corrupt("superblock map symbol"));
        }
        Ok((node - 7) as u8)
    }
}

#[cfg(feature = "encode")]
pub(super) struct Encoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

#[cfg(feature = "encode")]
impl Encoder {
    pub(super) fn new() -> Self {
        Self {
            low: 0,
            range: 0xffff_ffff,
            cache: 0,
            cache_size: 1,
            out: Vec::new(),
        }
    }

    fn shift_low(&mut self) {
        if (self.low as u32) < 0xff00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xff;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xff) as u8;
        }
        self.cache_size += 1;
        self.low = (self.low & 0x00ff_ffff) << 8;
    }

    pub(super) fn bit(&mut self, prob: &mut u16, bit: bool) {
        let bound = (self.range >> PROB_BITS) * *prob as u32;
        if !bit {
            self.range = bound;
            *prob += (PROB_ONE - *prob) >> SHIFT;
        } else {
            self.low += bound as u64;
            self.range -= bound;
            *prob -= *prob >> SHIFT;
        }
        while self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    fn flush(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out.remove(0);
        self.out
    }
}

pub(super) struct Decoder<'a> {
    bytes: &'a [u8],
    /// Bytes read, including the zeros read past the end.
    pos: usize,
    code: u32,
    range: u32,
}

impl<'a> Decoder<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        let mut d = Self {
            bytes,
            pos: 0,
            code: 0,
            range: 0xffff_ffff,
        };
        for _ in 0..4 {
            d.code = d.code << 8 | d.next() as u32;
        }
        d
    }

    #[inline]
    fn next(&mut self) -> u8 {
        let b = self.bytes.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    pub(super) fn bit(&mut self, prob: &mut u16) -> bool {
        let bound = (self.range >> PROB_BITS) * *prob as u32;
        let bit = if self.code < bound {
            self.range = bound;
            *prob += (PROB_ONE - *prob) >> SHIFT;
            false
        } else {
            self.code -= bound;
            self.range -= bound;
            *prob -= *prob >> SHIFT;
            true
        };
        while self.range < TOP {
            self.range <<= 8;
            self.code = self.code << 8 | self.next() as u32;
        }
        bit
    }
}

// V4 uses the same symbol model with a strict, untrimmed termination. Its
// complete code is the lower endpoint of the final interval, so the decoder
// must consume exactly the framed bytes and finish with a zero remainder.
fn v4_context(index: usize, col: usize, columns: usize, symbol: impl Fn(usize) -> u8) -> usize {
    let left = if col > 0 { symbol(index - 1) } else { 0 };
    let up = if index >= columns {
        symbol(index - columns)
    } else {
        0
    };
    usize::from(left.min(2)) * 3 + usize::from(up.min(2))
}

#[cfg(feature = "encode")]
pub(crate) fn encode_v4_partitions(
    rows: usize,
    cols: usize,
    symbol: impl Fn(usize) -> u8,
) -> Result<Vec<u8>, Error> {
    let columns = cols.div_ceil(2);
    let mut encoder = Encoder::new();
    // At most four bits per cell and one refill per bit (p stays in
    // 31..=4065), plus the five-byte flush before removing the carry.
    let capacity = rows
        .div_ceil(2)
        .checked_mul(columns)
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_add(5))
        .ok_or(Error::TooLarge)?;
    encoder
        .out
        .try_reserve_exact(capacity)
        .map_err(|_| Error::TooLarge)?;
    write_v4_partition_symbols(&mut encoder, rows, cols, symbol);
    Ok(encoder.flush())
}

#[cfg(feature = "encode")]
pub(super) fn write_v4_partition_symbols(
    encoder: &mut Encoder,
    rows: usize,
    cols: usize,
    symbol: impl Fn(usize) -> u8,
) {
    let mut model = Model::new();
    let columns = cols.div_ceil(2);
    for (y, x, _) in map_groups(rows, cols) {
        let col = x / 2;
        let index = y / 2 * columns + col;
        model.write_symbol(
            encoder,
            v4_context(index, col, columns, &symbol),
            symbol(index),
        );
    }
}

pub(crate) fn decode_v4_partitions(
    bytes: &[u8],
    rows: usize,
    cols: usize,
    symbols: &mut [u8],
    poll: impl FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    if bytes.len() < 4 {
        return Err(Error::Corrupt("V4 truncated partition range map"));
    }
    let mut decoder = Decoder::new(bytes);
    read_v4_partition_symbols(&mut decoder, rows, cols, symbols, poll)?;
    if decoder.pos != bytes.len() || decoder.code != 0 {
        return Err(Error::Corrupt("V4 partition range map termination"));
    }
    Ok(())
}

pub(super) fn read_v4_partition_symbols(
    decoder: &mut Decoder<'_>,
    rows: usize,
    cols: usize,
    symbols: &mut [u8],
    mut poll: impl FnMut() -> Result<(), Error>,
) -> Result<(), Error> {
    let columns = cols.div_ceil(2);
    let mut model = Model::new();
    let mut merged = false;
    for (y, x, present) in map_groups(rows, cols) {
        let col = x / 2;
        let index = y / 2 * columns + col;
        if index.is_multiple_of(32) {
            poll()?;
        }
        let ctx = v4_context(index, col, columns, |i| symbols[i]);
        let symbol = model.read_symbol(decoder, ctx)?;
        if decoder.pos > decoder.bytes.len() {
            return Err(Error::Corrupt("V4 truncated partition range map"));
        }
        if (0..4).any(|i| PARTITIONS[symbol as usize][i] != 0 && !present[i]) {
            return Err(Error::Corrupt("V4 merge crosses group edge"));
        }
        symbols[index] = symbol;
        merged |= symbol != 0;
    }
    if !merged {
        return Err(Error::Corrupt("V4 partition range map termination"));
    }
    Ok(())
}

// ---- the joint map of small transforms (SPEC 2.11.1) -------------------

#[cfg(all(test, feature = "encode"))]
mod range_tests {
    use super::*;

    fn xorshift(seed: &mut u32) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed
    }

    #[test]
    fn range_coder_round_trips_random_bits_with_skewed_probabilities() {
        let mut seed = 0x1234_5678u32;
        for n in [0usize, 1, 2, 7, 100, 5000] {
            for skew in [1u32, 4, 50] {
                let bits: Vec<(usize, bool)> = (0..n)
                    .map(|_| {
                        let c = (xorshift(&mut seed) % 3) as usize;
                        (c, xorshift(&mut seed).is_multiple_of(skew))
                    })
                    .collect();
                let mut p = [PROB_ONE / 2; 3];
                let mut e = Encoder::new();
                for &(c, b) in &bits {
                    e.bit(&mut p[c], b);
                }
                let out = e.flush();
                let mut p = [PROB_ONE / 2; 3];
                let mut d = Decoder::new(&out);
                for (i, &(c, b)) in bits.iter().enumerate() {
                    assert_eq!(d.bit(&mut p[c]), b, "n {n} skew {skew} bit {i}");
                }
                assert_eq!(d.pos, out.len(), "n {n} skew {skew}");
                assert_eq!(d.code, 0, "n {n} skew {skew}");
            }
        }
    }
}

/// V4's joint settings stream. The merge bit and optional partition symbols
/// precede the parent flags, with a single range endpoint for the group.
pub(crate) mod joint {
    #[cfg(feature = "encode")]
    use super::Encoder;
    use super::{Decoder, PARTITIONS, PROB_ONE, read_v4_partition_symbols};
    use crate::Error;
    #[cfg(feature = "encode")]
    use alloc::vec::Vec;

    struct ParentModel {
        nonzero: [u16; 4],
        plane: [u16; 24],
    }

    impl ParentModel {
        fn new() -> Self {
            Self {
                nonzero: [PROB_ONE / 2; 4],
                plane: [PROB_ONE / 2; 24],
            }
        }

        #[inline]
        fn mask(
            &mut self,
            left: u8,
            above: u8,
            mut bit: impl FnMut(&mut u16, usize) -> bool,
        ) -> u8 {
            let context = 2 * usize::from(left != 0) + usize::from(above != 0);
            // Index three identifies the presence decision to the encoder.
            if !bit(&mut self.nonzero[context], 3) {
                return 0;
            }
            let mut mask = 0;
            for plane in 0..3 {
                if plane == 2 && mask == 0 {
                    return 4;
                }
                let luma = usize::from(plane != 0 && mask & 1 != 0);
                let context = 8 * plane
                    + 4 * usize::from(left >> plane & 1)
                    + 2 * usize::from(above >> plane & 1)
                    + luma;
                mask |= u8::from(bit(&mut self.plane[context], plane)) << plane;
            }
            mask
        }
    }

    // One merge-presence decision, at most four decisions per cell and
    // four per parent. The probability floor allows at most one byte of
    // renormalization per decision. The endpoint contributes four bytes.
    pub(crate) const fn max_bytes(cells: u128, parents: u128) -> u128 {
        4 * (cells + parents) + 5
    }

    #[inline]
    fn merged(partition: u8, y: usize, x: usize) -> bool {
        PARTITIONS[partition as usize][2 * (y & 1) + (x & 1)] != 0
    }

    #[cfg(feature = "encode")]
    pub(crate) fn encode(
        rows: usize,
        columns: usize,
        partition: impl Fn(usize) -> u8,
        flag: impl Fn(usize, usize) -> u8,
    ) -> Result<Option<Vec<u8>>, Error> {
        let cell_columns = columns.div_ceil(2);
        let cells = rows.div_ceil(2) as u128 * cell_columns as u128;
        let parents = rows as u128 * columns as u128;
        let bound = usize::try_from(max_bytes(cells, parents) + 1).map_err(|_| Error::TooLarge)?;
        let mut encoder = Encoder::new();
        encoder
            .out
            .try_reserve_exact(bound)
            .map_err(|_| Error::TooLarge)?;
        let has_merges = (0..cells as usize).any(|i| partition(i) != 0);
        encoder.bit(&mut (PROB_ONE / 2), has_merges);
        if has_merges {
            super::write_v4_partition_symbols(&mut encoder, rows, columns, &partition);
        }
        let mut model = ParentModel::new();
        let mut any = false;
        for y in 0..rows {
            for x in 0..columns {
                if merged(partition(y / 2 * cell_columns + x / 2), y, x) {
                    continue;
                }
                let mask = flag(y, x);
                any |= mask != 0;
                let left =
                    if x == 0 || merged(partition(y / 2 * cell_columns + (x - 1) / 2), y, x - 1) {
                        0
                    } else {
                        flag(y, x - 1)
                    };
                let above =
                    if y == 0 || merged(partition((y - 1) / 2 * cell_columns + x / 2), y - 1, x) {
                        0
                    } else {
                        flag(y - 1, x)
                    };
                let recovered = model.mask(left, above, |probability, plane| {
                    let set = if plane == 3 {
                        mask != 0
                    } else {
                        mask >> plane & 1 != 0
                    };
                    encoder.bit(probability, set);
                    set
                });
                debug_assert_eq!(recovered, mask);
            }
        }
        Ok(any.then(|| encoder.flush()))
    }

    pub(crate) fn decode(
        bytes: &[u8],
        rows: usize,
        columns: usize,
        allow_merges: bool,
        partitions: &mut [u8],
        flags: &mut [u8],
        mut poll: impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        if bytes.len() < 4
            || bytes.len() as u128 > max_bytes(partitions.len() as u128, flags.len() as u128)
        {
            return Err(Error::Corrupt("V4 joint settings range length"));
        }
        let mut decoder = Decoder::new(bytes);
        if decoder.bit(&mut (PROB_ONE / 2)) {
            if !allow_merges {
                return Err(Error::Corrupt("V4 joint settings merge without capability"));
            }
            read_v4_partition_symbols(&mut decoder, rows, columns, partitions, &mut poll)?;
        }
        let cell_columns = columns.div_ceil(2);
        let mut model = ParentModel::new();
        let mut any = false;
        for y in 0..rows {
            for x in 0..columns {
                if x.is_multiple_of(32) {
                    poll()?;
                }
                if merged(partitions[y / 2 * cell_columns + x / 2], y, x) {
                    continue;
                }
                let index = y * columns + x;
                let left = if x == 0 { 0 } else { flags[index - 1] };
                let above = if y == 0 { 0 } else { flags[index - columns] };
                let mask = model.mask(left, above, |probability, _| decoder.bit(probability));
                if decoder.pos > bytes.len() {
                    return Err(Error::Corrupt("V4 truncated joint settings"));
                }
                flags[index] = mask;
                any |= mask != 0;
            }
        }
        if !any || decoder.pos != bytes.len() || decoder.code != 0 {
            return Err(Error::Corrupt("V4 joint settings range termination"));
        }
        Ok(())
    }
}
