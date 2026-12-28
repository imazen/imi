//! Pure safe-Rust (`#![forbid(unsafe_code)]`, `#![no_std]`) unkeyed BLAKE3-256
//! for public IMI content integrity (`cSUM`, `pSUM`, frame references, scoped
//! checks, and archive digests).
//!
//! This module is scoped strictly to public content integrity — not keyed MACs,
//! secret-bearing cryptography, or formal constant-time / state-erasure claims.
//! Callers requiring FIPS-validated modules, hardware-accelerated SHA-NI/asm,
//! or secret-bearing cryptography should inject an external [`crate::HashProvider`].

use core::num::Wrapping as W;

use crate::Error;

type Cv = [u32; 8];

const IV: Cv = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const START: u32 = 1;
const END: u32 = 2;
const PARENT: u32 = 4;
const ROOT: u32 = 8;

/// Subtree size (256 chunks = 256 KiB) for multi-core parallel BLAKE3 over
/// `crate::par::par_map`. Exact multiple of AVX-512 (16 KiB), AVX2 (8 KiB),
/// and NEON / WASM128 (4 KiB) SIMD batches.
const PAR_SUBTREE_CHUNKS: usize = 256;
const PAR_SUBTREE_BYTES: usize = PAR_SUBTREE_CHUNKS * 1024;

macro_rules! scalar_rot {
    ($x:expr, $n:literal) => {
        W($x.0.rotate_right($n))
    };
}

macro_rules! scalar_rounds {
    ($v:ident, $m:ident) => {{
        macro_rules! g {
            ($a:literal, $b:literal, $c:literal, $d:literal, $x:literal, $y:literal) => {{
                let (mut a, mut b, mut c, mut d) = ($v[$a], $v[$b], $v[$c], $v[$d]);
                a = a + b + $m[$x];
                d = scalar_rot!((d ^ a), 16);
                c += d;
                b = scalar_rot!((b ^ c), 12);
                a = a + b + $m[$y];
                d = scalar_rot!((d ^ a), 8);
                c += d;
                b = scalar_rot!((b ^ c), 7);
                $v[$a] = a;
                $v[$b] = b;
                $v[$c] = c;
                $v[$d] = d;
            }};
        }
        for _ in 0..7 {
            g!(0, 4, 8, 12, 0, 1);
            g!(1, 5, 9, 13, 2, 3);
            g!(2, 6, 10, 14, 4, 5);
            g!(3, 7, 11, 15, 6, 7);
            g!(0, 5, 10, 15, 8, 9);
            g!(1, 6, 11, 12, 10, 11);
            g!(2, 7, 8, 13, 12, 13);
            g!(3, 4, 9, 14, 14, 15);
            $m = [
                $m[2], $m[6], $m[3], $m[10], $m[7], $m[0], $m[4], $m[13], $m[1], $m[11], $m[12],
                $m[5], $m[9], $m[14], $m[15], $m[8],
            ];
        }
    }};
}

/// Unrolled 7-round BLAKE3 schedule invoking `$round!(m0..m15)` with direct
/// message-word indexing (avoids 16-register permutation moves every round).
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
macro_rules! blake3_7rounds {
    ($r:ident, $round:ident) => {{
        $round!(
            $r[0], $r[1], $r[2], $r[3], $r[4], $r[5], $r[6], $r[7], $r[8], $r[9], $r[10], $r[11],
            $r[12], $r[13], $r[14], $r[15]
        );
        $round!(
            $r[2], $r[6], $r[3], $r[10], $r[7], $r[0], $r[4], $r[13], $r[1], $r[11], $r[12], $r[5],
            $r[9], $r[14], $r[15], $r[8]
        );
        $round!(
            $r[3], $r[4], $r[10], $r[12], $r[13], $r[2], $r[7], $r[14], $r[6], $r[5], $r[9], $r[0],
            $r[11], $r[15], $r[8], $r[1]
        );
        $round!(
            $r[10], $r[7], $r[12], $r[9], $r[14], $r[3], $r[13], $r[15], $r[4], $r[0], $r[11],
            $r[2], $r[5], $r[8], $r[1], $r[6]
        );
        $round!(
            $r[12], $r[13], $r[9], $r[11], $r[15], $r[10], $r[14], $r[8], $r[7], $r[2], $r[5],
            $r[3], $r[0], $r[1], $r[6], $r[4]
        );
        $round!(
            $r[9], $r[14], $r[11], $r[5], $r[8], $r[12], $r[15], $r[1], $r[13], $r[3], $r[0],
            $r[10], $r[2], $r[6], $r[4], $r[7]
        );
        $round!(
            $r[11], $r[15], $r[5], $r[0], $r[1], $r[9], $r[8], $r[6], $r[14], $r[10], $r[2],
            $r[12], $r[3], $r[4], $r[7], $r[13]
        );
    }};
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    core::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

struct Node {
    cv: Cv,
    block: [u32; 16],
    counter: u64,
    len: u32,
    flags: u32,
}

impl Node {
    #[inline(never)]
    fn compress(&self, counter: u64, extra: u32) -> [u32; 16] {
        let mut v = [W(0); 16];
        v[..8].copy_from_slice(&self.cv.map(W));
        v[8..12].copy_from_slice(&IV.map(W)[..4]);
        v[12..].copy_from_slice(
            &[
                counter as u32,
                (counter >> 32) as u32,
                self.len,
                self.flags | extra,
            ]
            .map(W),
        );
        let mut m = self.block.map(W);
        scalar_rounds!(v, m);
        core::array::from_fn(|i| {
            if i < 8 {
                v[i].0 ^ v[i + 8].0
            } else {
                v[i].0 ^ self.cv[i - 8]
            }
        })
    }

    fn root32(&self) -> [u8; 32] {
        let out = self.compress(0, ROOT);
        let low: Cv = out[..8].try_into().unwrap();
        low.map(u32::to_le_bytes).as_flattened().try_into().unwrap()
    }

    fn chaining(&self) -> Cv {
        self.compress(self.counter, 0)[..8].try_into().unwrap()
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod simd_x86 {
    use super::*;
    use archmage::prelude::*;

    #[cfg(feature = "avx512")]
    #[rite(import_intrinsics)]
    fn transpose16x16_u32(_t: X64V4Token, r: &mut [__m512i; 16]) {
        let a0 = _mm512_unpacklo_epi32(r[0], r[1]);
        let a1 = _mm512_unpackhi_epi32(r[0], r[1]);
        let a2 = _mm512_unpacklo_epi32(r[2], r[3]);
        let a3 = _mm512_unpackhi_epi32(r[2], r[3]);
        let a4 = _mm512_unpacklo_epi32(r[4], r[5]);
        let a5 = _mm512_unpackhi_epi32(r[4], r[5]);
        let a6 = _mm512_unpacklo_epi32(r[6], r[7]);
        let a7 = _mm512_unpackhi_epi32(r[6], r[7]);
        let a8 = _mm512_unpacklo_epi32(r[8], r[9]);
        let a9 = _mm512_unpackhi_epi32(r[8], r[9]);
        let a10 = _mm512_unpacklo_epi32(r[10], r[11]);
        let a11 = _mm512_unpackhi_epi32(r[10], r[11]);
        let a12 = _mm512_unpacklo_epi32(r[12], r[13]);
        let a13 = _mm512_unpackhi_epi32(r[12], r[13]);
        let a14 = _mm512_unpacklo_epi32(r[14], r[15]);
        let a15 = _mm512_unpackhi_epi32(r[14], r[15]);

        let b0 = _mm512_unpacklo_epi64(a0, a2);
        let b1 = _mm512_unpackhi_epi64(a0, a2);
        let b2 = _mm512_unpacklo_epi64(a1, a3);
        let b3 = _mm512_unpackhi_epi64(a1, a3);
        let b4 = _mm512_unpacklo_epi64(a4, a6);
        let b5 = _mm512_unpackhi_epi64(a4, a6);
        let b6 = _mm512_unpacklo_epi64(a5, a7);
        let b7 = _mm512_unpackhi_epi64(a5, a7);
        let b8 = _mm512_unpacklo_epi64(a8, a10);
        let b9 = _mm512_unpackhi_epi64(a8, a10);
        let b10 = _mm512_unpacklo_epi64(a9, a11);
        let b11 = _mm512_unpackhi_epi64(a9, a11);
        let b12 = _mm512_unpacklo_epi64(a12, a14);
        let b13 = _mm512_unpackhi_epi64(a12, a14);
        let b14 = _mm512_unpacklo_epi64(a13, a15);
        let b15 = _mm512_unpackhi_epi64(a13, a15);

        let c0 = _mm512_shuffle_i32x4::<0x88>(b0, b4);
        let c1 = _mm512_shuffle_i32x4::<0x88>(b1, b5);
        let c2 = _mm512_shuffle_i32x4::<0x88>(b2, b6);
        let c3 = _mm512_shuffle_i32x4::<0x88>(b3, b7);
        let c4 = _mm512_shuffle_i32x4::<0xDD>(b0, b4);
        let c5 = _mm512_shuffle_i32x4::<0xDD>(b1, b5);
        let c6 = _mm512_shuffle_i32x4::<0xDD>(b2, b6);
        let c7 = _mm512_shuffle_i32x4::<0xDD>(b3, b7);
        let c8 = _mm512_shuffle_i32x4::<0x88>(b8, b12);
        let c9 = _mm512_shuffle_i32x4::<0x88>(b9, b13);
        let c10 = _mm512_shuffle_i32x4::<0x88>(b10, b14);
        let c11 = _mm512_shuffle_i32x4::<0x88>(b11, b15);
        let c12 = _mm512_shuffle_i32x4::<0xDD>(b8, b12);
        let c13 = _mm512_shuffle_i32x4::<0xDD>(b9, b13);
        let c14 = _mm512_shuffle_i32x4::<0xDD>(b10, b14);
        let c15 = _mm512_shuffle_i32x4::<0xDD>(b11, b15);

        r[0] = _mm512_shuffle_i32x4::<0x88>(c0, c8);
        r[1] = _mm512_shuffle_i32x4::<0x88>(c1, c9);
        r[2] = _mm512_shuffle_i32x4::<0x88>(c2, c10);
        r[3] = _mm512_shuffle_i32x4::<0x88>(c3, c11);
        r[4] = _mm512_shuffle_i32x4::<0x88>(c4, c12);
        r[5] = _mm512_shuffle_i32x4::<0x88>(c5, c13);
        r[6] = _mm512_shuffle_i32x4::<0x88>(c6, c14);
        r[7] = _mm512_shuffle_i32x4::<0x88>(c7, c15);
        r[8] = _mm512_shuffle_i32x4::<0xDD>(c0, c8);
        r[9] = _mm512_shuffle_i32x4::<0xDD>(c1, c9);
        r[10] = _mm512_shuffle_i32x4::<0xDD>(c2, c10);
        r[11] = _mm512_shuffle_i32x4::<0xDD>(c3, c11);
        r[12] = _mm512_shuffle_i32x4::<0xDD>(c4, c12);
        r[13] = _mm512_shuffle_i32x4::<0xDD>(c5, c13);
        r[14] = _mm512_shuffle_i32x4::<0xDD>(c6, c14);
        r[15] = _mm512_shuffle_i32x4::<0xDD>(c7, c15);
    }

    #[cfg(feature = "avx512")]
    #[arcane(import_intrinsics)]
    pub(super) fn chunks16(
        token: X64V4Token,
        key: Cv,
        flags: u32,
        counter: u64,
        input: &[u8; 16 * 1024],
    ) -> [Cv; 16] {
        let mut cv = [
            _mm512_set1_epi32(key[0] as i32),
            _mm512_set1_epi32(key[1] as i32),
            _mm512_set1_epi32(key[2] as i32),
            _mm512_set1_epi32(key[3] as i32),
            _mm512_set1_epi32(key[4] as i32),
            _mm512_set1_epi32(key[5] as i32),
            _mm512_set1_epi32(key[6] as i32),
            _mm512_set1_epi32(key[7] as i32),
        ];
        let iv0 = _mm512_set1_epi32(IV[0] as i32);
        let iv1 = _mm512_set1_epi32(IV[1] as i32);
        let iv2 = _mm512_set1_epi32(IV[2] as i32);
        let iv3 = _mm512_set1_epi32(IV[3] as i32);
        let lo_arr: [i32; 16] = core::array::from_fn(|i| (counter + i as u64) as i32);
        let hi_arr: [i32; 16] = core::array::from_fn(|i| ((counter + i as u64) >> 32) as i32);
        let lo = _mm512_loadu_si512(&lo_arr);
        let hi = _mm512_loadu_si512(&hi_arr);
        let blen = _mm512_set1_epi32(64);

        for block in 0..16 {
            let f = flags
                | if block == 0 {
                    START
                } else if block == 15 {
                    END
                } else {
                    0
                };
            let fv = _mm512_set1_epi32(f as i32);

            let mut r: [__m512i; 16] = core::array::from_fn(|lane| {
                let off = lane * 1024 + block * 64;
                let bytes: &[u8; 64] = input[off..off + 64].try_into().unwrap();
                _mm512_loadu_si512(bytes)
            });
            transpose16x16_u32(token, &mut r);

            let mut v = [
                cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7], iv0, iv1, iv2, iv3, lo, hi,
                blen, fv,
            ];

            macro_rules! g {
                ($a:literal, $b:literal, $c:literal, $d:literal, $mx:expr, $my:expr) => {{
                    v[$a] = _mm512_add_epi32(_mm512_add_epi32(v[$a], v[$b]), $mx);
                    v[$d] = _mm512_ror_epi32::<16>(_mm512_xor_si512(v[$d], v[$a]));
                    v[$c] = _mm512_add_epi32(v[$c], v[$d]);
                    v[$b] = _mm512_ror_epi32::<12>(_mm512_xor_si512(v[$b], v[$c]));
                    v[$a] = _mm512_add_epi32(_mm512_add_epi32(v[$a], v[$b]), $my);
                    v[$d] = _mm512_ror_epi32::<8>(_mm512_xor_si512(v[$d], v[$a]));
                    v[$c] = _mm512_add_epi32(v[$c], v[$d]);
                    v[$b] = _mm512_ror_epi32::<7>(_mm512_xor_si512(v[$b], v[$c]));
                }};
            }
            macro_rules! round {
                ($m0:expr, $m1:expr, $m2:expr, $m3:expr, $m4:expr, $m5:expr, $m6:expr, $m7:expr,
                 $m8:expr, $m9:expr, $m10:expr, $m11:expr, $m12:expr, $m13:expr, $m14:expr, $m15:expr) => {{
                    g!(0, 4, 8, 12, $m0, $m1);
                    g!(1, 5, 9, 13, $m2, $m3);
                    g!(2, 6, 10, 14, $m4, $m5);
                    g!(3, 7, 11, 15, $m6, $m7);
                    g!(0, 5, 10, 15, $m8, $m9);
                    g!(1, 6, 11, 12, $m10, $m11);
                    g!(2, 7, 8, 13, $m12, $m13);
                    g!(3, 4, 9, 14, $m14, $m15);
                }};
            }

            blake3_7rounds!(r, round);

            for i in 0..8 {
                cv[i] = _mm512_xor_si512(v[i], v[i + 8]);
            }
        }

        let mut rows = [[0u32; 16]; 8];
        for i in 0..8 {
            let mut arr = [0i32; 16];
            _mm512_storeu_si512(&mut arr, cv[i]);
            rows[i] = arr.map(|x| x as u32);
        }
        core::array::from_fn(|lane| core::array::from_fn(|w| rows[w][lane]))
    }

    #[rite(import_intrinsics)]
    fn transpose8x8_u32(_t: X64V3Token, r: &[__m256i; 8]) -> [__m256i; 8] {
        let a0 = _mm256_unpacklo_epi32(r[0], r[1]);
        let a1 = _mm256_unpackhi_epi32(r[0], r[1]);
        let a2 = _mm256_unpacklo_epi32(r[2], r[3]);
        let a3 = _mm256_unpackhi_epi32(r[2], r[3]);
        let a4 = _mm256_unpacklo_epi32(r[4], r[5]);
        let a5 = _mm256_unpackhi_epi32(r[4], r[5]);
        let a6 = _mm256_unpacklo_epi32(r[6], r[7]);
        let a7 = _mm256_unpackhi_epi32(r[6], r[7]);

        let b0 = _mm256_unpacklo_epi64(a0, a2);
        let b1 = _mm256_unpackhi_epi64(a0, a2);
        let b2 = _mm256_unpacklo_epi64(a1, a3);
        let b3 = _mm256_unpackhi_epi64(a1, a3);
        let b4 = _mm256_unpacklo_epi64(a4, a6);
        let b5 = _mm256_unpackhi_epi64(a4, a6);
        let b6 = _mm256_unpacklo_epi64(a5, a7);
        let b7 = _mm256_unpackhi_epi64(a5, a7);

        [
            _mm256_permute2x128_si256::<0x20>(b0, b4),
            _mm256_permute2x128_si256::<0x20>(b1, b5),
            _mm256_permute2x128_si256::<0x20>(b2, b6),
            _mm256_permute2x128_si256::<0x20>(b3, b7),
            _mm256_permute2x128_si256::<0x31>(b0, b4),
            _mm256_permute2x128_si256::<0x31>(b1, b5),
            _mm256_permute2x128_si256::<0x31>(b2, b6),
            _mm256_permute2x128_si256::<0x31>(b3, b7),
        ]
    }

    #[arcane(import_intrinsics)]
    pub(super) fn chunks8(
        token: X64V3Token,
        key: Cv,
        flags: u32,
        counter: u64,
        input: &[u8; 8 * 1024],
    ) -> [Cv; 8] {
        let mut cv = [
            _mm256_set1_epi32(key[0] as i32),
            _mm256_set1_epi32(key[1] as i32),
            _mm256_set1_epi32(key[2] as i32),
            _mm256_set1_epi32(key[3] as i32),
            _mm256_set1_epi32(key[4] as i32),
            _mm256_set1_epi32(key[5] as i32),
            _mm256_set1_epi32(key[6] as i32),
            _mm256_set1_epi32(key[7] as i32),
        ];
        let iv0 = _mm256_set1_epi32(IV[0] as i32);
        let iv1 = _mm256_set1_epi32(IV[1] as i32);
        let iv2 = _mm256_set1_epi32(IV[2] as i32);
        let iv3 = _mm256_set1_epi32(IV[3] as i32);
        let lo_arr: [i32; 8] = core::array::from_fn(|i| (counter + i as u64) as i32);
        let hi_arr: [i32; 8] = core::array::from_fn(|i| ((counter + i as u64) >> 32) as i32);
        let lo = _mm256_loadu_si256(&lo_arr);
        let hi = _mm256_loadu_si256(&hi_arr);
        let blen = _mm256_set1_epi32(64);
        let rot16_mask = _mm256_setr_epi8(
            2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11,
            8, 9, 14, 15, 12, 13,
        );
        let rot8_mask = _mm256_setr_epi8(
            1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12, 1, 2, 3, 0, 5, 6, 7, 4, 9, 10,
            11, 8, 13, 14, 15, 12,
        );

        for block in 0..16 {
            let f = flags
                | if block == 0 {
                    START
                } else if block == 15 {
                    END
                } else {
                    0
                };
            let fv = _mm256_set1_epi32(f as i32);

            let lo_in: [__m256i; 8] = core::array::from_fn(|lane| {
                let off = lane * 1024 + block * 64;
                let bytes: &[u8; 32] = input[off..off + 32].try_into().unwrap();
                _mm256_loadu_si256(bytes)
            });
            let hi_in: [__m256i; 8] = core::array::from_fn(|lane| {
                let off = lane * 1024 + block * 64 + 32;
                let bytes: &[u8; 32] = input[off..off + 32].try_into().unwrap();
                _mm256_loadu_si256(bytes)
            });
            let t0 = transpose8x8_u32(token, &lo_in);
            let t1 = transpose8x8_u32(token, &hi_in);
            let r = [
                t0[0], t0[1], t0[2], t0[3], t0[4], t0[5], t0[6], t0[7], t1[0], t1[1], t1[2], t1[3],
                t1[4], t1[5], t1[6], t1[7],
            ];

            let mut v = [
                cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7], iv0, iv1, iv2, iv3, lo, hi,
                blen, fv,
            ];

            macro_rules! g {
                ($a:literal, $b:literal, $c:literal, $d:literal, $mx:expr, $my:expr) => {{
                    v[$a] = _mm256_add_epi32(_mm256_add_epi32(v[$a], v[$b]), $mx);
                    v[$d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[$d], v[$a]), rot16_mask);
                    v[$c] = _mm256_add_epi32(v[$c], v[$d]);
                    let xb = _mm256_xor_si256(v[$b], v[$c]);
                    v[$b] =
                        _mm256_or_si256(_mm256_srli_epi32::<12>(xb), _mm256_slli_epi32::<20>(xb));
                    v[$a] = _mm256_add_epi32(_mm256_add_epi32(v[$a], v[$b]), $my);
                    v[$d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[$d], v[$a]), rot8_mask);
                    v[$c] = _mm256_add_epi32(v[$c], v[$d]);
                    let xb2 = _mm256_xor_si256(v[$b], v[$c]);
                    v[$b] =
                        _mm256_or_si256(_mm256_srli_epi32::<7>(xb2), _mm256_slli_epi32::<25>(xb2));
                }};
            }
            macro_rules! round {
                ($m0:expr, $m1:expr, $m2:expr, $m3:expr, $m4:expr, $m5:expr, $m6:expr, $m7:expr,
                 $m8:expr, $m9:expr, $m10:expr, $m11:expr, $m12:expr, $m13:expr, $m14:expr, $m15:expr) => {{
                    g!(0, 4, 8, 12, $m0, $m1);
                    g!(1, 5, 9, 13, $m2, $m3);
                    g!(2, 6, 10, 14, $m4, $m5);
                    g!(3, 7, 11, 15, $m6, $m7);
                    g!(0, 5, 10, 15, $m8, $m9);
                    g!(1, 6, 11, 12, $m10, $m11);
                    g!(2, 7, 8, 13, $m12, $m13);
                    g!(3, 4, 9, 14, $m14, $m15);
                }};
            }

            blake3_7rounds!(r, round);

            for i in 0..8 {
                cv[i] = _mm256_xor_si256(v[i], v[i + 8]);
            }
        }

        let transposed = transpose8x8_u32(token, &cv);
        core::array::from_fn(|lane| {
            let mut arr = [0i32; 8];
            _mm256_storeu_si256(&mut arr, transposed[lane]);
            arr.map(|x| x as u32)
        })
    }

    #[rite(import_intrinsics)]
    fn transpose4x4_u32(_t: X64V3Token, r: [__m128i; 4]) -> [__m128i; 4] {
        let t0 = _mm_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm_unpackhi_epi32(r[2], r[3]);
        [
            _mm_unpacklo_epi64(t0, t2),
            _mm_unpackhi_epi64(t0, t2),
            _mm_unpacklo_epi64(t1, t3),
            _mm_unpackhi_epi64(t1, t3),
        ]
    }

    #[arcane(import_intrinsics)]
    pub(super) fn chunks4(
        token: X64V3Token,
        key: Cv,
        flags: u32,
        counter: u64,
        input: &[u8; 4 * 1024],
    ) -> [Cv; 4] {
        let mut cv = [
            _mm_set1_epi32(key[0] as i32),
            _mm_set1_epi32(key[1] as i32),
            _mm_set1_epi32(key[2] as i32),
            _mm_set1_epi32(key[3] as i32),
            _mm_set1_epi32(key[4] as i32),
            _mm_set1_epi32(key[5] as i32),
            _mm_set1_epi32(key[6] as i32),
            _mm_set1_epi32(key[7] as i32),
        ];
        let iv0 = _mm_set1_epi32(IV[0] as i32);
        let iv1 = _mm_set1_epi32(IV[1] as i32);
        let iv2 = _mm_set1_epi32(IV[2] as i32);
        let iv3 = _mm_set1_epi32(IV[3] as i32);
        let lo_arr: [i32; 4] = core::array::from_fn(|i| (counter + i as u64) as i32);
        let hi_arr: [i32; 4] = core::array::from_fn(|i| ((counter + i as u64) >> 32) as i32);
        let lo = _mm_loadu_si128(&lo_arr);
        let hi = _mm_loadu_si128(&hi_arr);
        let blen = _mm_set1_epi32(64);
        let rot16_mask = _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
        let rot8_mask = _mm_setr_epi8(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);

        for block in 0..16 {
            let f = flags
                | if block == 0 {
                    START
                } else if block == 15 {
                    END
                } else {
                    0
                };
            let fv = _mm_set1_epi32(f as i32);
            let mut r = [_mm_setzero_si128(); 16];
            for q in 0..4 {
                let row: [__m128i; 4] = core::array::from_fn(|lane| {
                    let off = lane * 1024 + block * 64 + q * 16;
                    let b: &[u8; 16] = input[off..off + 16].try_into().unwrap();
                    _mm_loadu_si128(b)
                });
                let t = transpose4x4_u32(token, row);
                r[q * 4] = t[0];
                r[q * 4 + 1] = t[1];
                r[q * 4 + 2] = t[2];
                r[q * 4 + 3] = t[3];
            }

            let mut v = [
                cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7], iv0, iv1, iv2, iv3, lo, hi,
                blen, fv,
            ];

            macro_rules! g {
                ($a:literal, $b:literal, $c:literal, $d:literal, $mx:expr, $my:expr) => {{
                    v[$a] = _mm_add_epi32(_mm_add_epi32(v[$a], v[$b]), $mx);
                    v[$d] = _mm_shuffle_epi8(_mm_xor_si128(v[$d], v[$a]), rot16_mask);
                    v[$c] = _mm_add_epi32(v[$c], v[$d]);
                    let xb = _mm_xor_si128(v[$b], v[$c]);
                    v[$b] = _mm_or_si128(_mm_srli_epi32::<12>(xb), _mm_slli_epi32::<20>(xb));
                    v[$a] = _mm_add_epi32(_mm_add_epi32(v[$a], v[$b]), $my);
                    v[$d] = _mm_shuffle_epi8(_mm_xor_si128(v[$d], v[$a]), rot8_mask);
                    v[$c] = _mm_add_epi32(v[$c], v[$d]);
                    let xb2 = _mm_xor_si128(v[$b], v[$c]);
                    v[$b] = _mm_or_si128(_mm_srli_epi32::<7>(xb2), _mm_slli_epi32::<25>(xb2));
                }};
            }
            macro_rules! round {
                ($m0:expr, $m1:expr, $m2:expr, $m3:expr, $m4:expr, $m5:expr, $m6:expr, $m7:expr,
                 $m8:expr, $m9:expr, $m10:expr, $m11:expr, $m12:expr, $m13:expr, $m14:expr, $m15:expr) => {{
                    g!(0, 4, 8, 12, $m0, $m1);
                    g!(1, 5, 9, 13, $m2, $m3);
                    g!(2, 6, 10, 14, $m4, $m5);
                    g!(3, 7, 11, 15, $m6, $m7);
                    g!(0, 5, 10, 15, $m8, $m9);
                    g!(1, 6, 11, 12, $m10, $m11);
                    g!(2, 7, 8, 13, $m12, $m13);
                    g!(3, 4, 9, 14, $m14, $m15);
                }};
            }

            blake3_7rounds!(r, round);

            for i in 0..8 {
                cv[i] = _mm_xor_si128(v[i], v[i + 8]);
            }
        }

        let lo4 = transpose4x4_u32(token, [cv[0], cv[1], cv[2], cv[3]]);
        let hi4 = transpose4x4_u32(token, [cv[4], cv[5], cv[6], cv[7]]);
        core::array::from_fn(|lane| {
            let mut a = [0i32; 4];
            let mut b = [0i32; 4];
            _mm_storeu_si128(&mut a, lo4[lane]);
            _mm_storeu_si128(&mut b, hi4[lane]);
            [
                a[0] as u32,
                a[1] as u32,
                a[2] as u32,
                a[3] as u32,
                b[0] as u32,
                b[1] as u32,
                b[2] as u32,
                b[3] as u32,
            ]
        })
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod simd_neon {
    use super::*;
    use archmage::prelude::*;

    #[rite(import_intrinsics)]
    fn rot16(_t: NeonToken, x: uint32x4_t) -> uint32x4_t {
        vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x)))
    }
    #[rite(import_intrinsics)]
    fn rot12(_t: NeonToken, x: uint32x4_t) -> uint32x4_t {
        vsliq_n_u32::<20>(vshrq_n_u32::<12>(x), x)
    }
    #[rite(import_intrinsics)]
    fn rot8(_t: NeonToken, x: uint32x4_t) -> uint32x4_t {
        vsliq_n_u32::<24>(vshrq_n_u32::<8>(x), x)
    }
    #[rite(import_intrinsics)]
    fn rot7(_t: NeonToken, x: uint32x4_t) -> uint32x4_t {
        vsliq_n_u32::<25>(vshrq_n_u32::<7>(x), x)
    }

    #[rite(import_intrinsics)]
    fn transpose4x4(
        _t: NeonToken,
        a: uint32x4_t,
        b: uint32x4_t,
        c: uint32x4_t,
        d: uint32x4_t,
    ) -> [uint32x4_t; 4] {
        let ab0 = vtrn1q_u32(a, b);
        let ab1 = vtrn2q_u32(a, b);
        let cd0 = vtrn1q_u32(c, d);
        let cd1 = vtrn2q_u32(c, d);
        [
            vreinterpretq_u32_u64(vzip1q_u64(
                vreinterpretq_u64_u32(ab0),
                vreinterpretq_u64_u32(cd0),
            )),
            vreinterpretq_u32_u64(vzip1q_u64(
                vreinterpretq_u64_u32(ab1),
                vreinterpretq_u64_u32(cd1),
            )),
            vreinterpretq_u32_u64(vzip2q_u64(
                vreinterpretq_u64_u32(ab0),
                vreinterpretq_u64_u32(cd0),
            )),
            vreinterpretq_u32_u64(vzip2q_u64(
                vreinterpretq_u64_u32(ab1),
                vreinterpretq_u64_u32(cd1),
            )),
        ]
    }

    #[arcane(import_intrinsics)]
    pub(super) fn neon4(
        token: NeonToken,
        key: Cv,
        flags: u32,
        counter: u64,
        input: &[u8; 4 * 1024],
    ) -> [Cv; 4] {
        let mut cv = [
            vdupq_n_u32(key[0]),
            vdupq_n_u32(key[1]),
            vdupq_n_u32(key[2]),
            vdupq_n_u32(key[3]),
            vdupq_n_u32(key[4]),
            vdupq_n_u32(key[5]),
            vdupq_n_u32(key[6]),
            vdupq_n_u32(key[7]),
        ];
        let iv0 = vdupq_n_u32(IV[0]);
        let iv1 = vdupq_n_u32(IV[1]);
        let iv2 = vdupq_n_u32(IV[2]);
        let iv3 = vdupq_n_u32(IV[3]);
        let lo_arr: [u32; 4] = core::array::from_fn(|i| (counter + i as u64) as u32);
        let hi_arr: [u32; 4] = core::array::from_fn(|i| ((counter + i as u64) >> 32) as u32);
        let lo = vld1q_u32(&lo_arr);
        let hi = vld1q_u32(&hi_arr);
        let blen = vdupq_n_u32(64);

        for block in 0..16 {
            let f = flags
                | if block == 0 {
                    START
                } else if block == 15 {
                    END
                } else {
                    0
                };
            let fv = vdupq_n_u32(f);
            let mut r = [vdupq_n_u32(0); 16];
            for q in 0..4 {
                let ld = |lane: usize| {
                    let off = lane * 1024 + block * 64 + q * 16;
                    let b: &[u8; 16] = input[off..off + 16].try_into().unwrap();
                    vreinterpretq_u32_u8(vld1q_u8(b))
                };
                let t = transpose4x4(token, ld(0), ld(1), ld(2), ld(3));
                r[q * 4] = t[0];
                r[q * 4 + 1] = t[1];
                r[q * 4 + 2] = t[2];
                r[q * 4 + 3] = t[3];
            }

            let mut v = [
                cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7], iv0, iv1, iv2, iv3, lo, hi,
                blen, fv,
            ];

            macro_rules! g {
                ($a:literal, $b:literal, $c:literal, $d:literal, $mx:expr, $my:expr) => {{
                    v[$a] = vaddq_u32(vaddq_u32(v[$a], v[$b]), $mx);
                    v[$d] = rot16(token, veorq_u32(v[$d], v[$a]));
                    v[$c] = vaddq_u32(v[$c], v[$d]);
                    v[$b] = rot12(token, veorq_u32(v[$b], v[$c]));
                    v[$a] = vaddq_u32(vaddq_u32(v[$a], v[$b]), $my);
                    v[$d] = rot8(token, veorq_u32(v[$d], v[$a]));
                    v[$c] = vaddq_u32(v[$c], v[$d]);
                    v[$b] = rot7(token, veorq_u32(v[$b], v[$c]));
                }};
            }
            macro_rules! round {
                ($m0:expr, $m1:expr, $m2:expr, $m3:expr, $m4:expr, $m5:expr, $m6:expr, $m7:expr,
                 $m8:expr, $m9:expr, $m10:expr, $m11:expr, $m12:expr, $m13:expr, $m14:expr, $m15:expr) => {{
                    g!(0, 4, 8, 12, $m0, $m1);
                    g!(1, 5, 9, 13, $m2, $m3);
                    g!(2, 6, 10, 14, $m4, $m5);
                    g!(3, 7, 11, 15, $m6, $m7);
                    g!(0, 5, 10, 15, $m8, $m9);
                    g!(1, 6, 11, 12, $m10, $m11);
                    g!(2, 7, 8, 13, $m12, $m13);
                    g!(3, 4, 9, 14, $m14, $m15);
                }};
            }

            blake3_7rounds!(r, round);

            for i in 0..8 {
                cv[i] = veorq_u32(v[i], v[i + 8]);
            }
        }

        let lo4 = transpose4x4(token, cv[0], cv[1], cv[2], cv[3]);
        let hi4 = transpose4x4(token, cv[4], cv[5], cv[6], cv[7]);
        let mut out = [[0u32; 8]; 4];
        for lane in 0..4 {
            let mut a = [0u32; 4];
            let mut b = [0u32; 4];
            vst1q_u32(&mut a, lo4[lane]);
            vst1q_u32(&mut b, hi4[lane]);
            out[lane][..4].copy_from_slice(&a);
            out[lane][4..].copy_from_slice(&b);
        }
        out
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd_wasm {
    use super::*;
    use archmage::prelude::*;
    use core::arch::wasm32::{
        i8x16_shuffle, i32x4_add, i32x4_shl, i32x4_shuffle, i64x2_shuffle, u32x4 as w_u32x4,
        u32x4_shr, u32x4_splat, v128, v128_or, v128_xor,
    };

    #[rite]
    fn t4x4(_t: Wasm128Token, r: [v128; 4]) -> [v128; 4] {
        let t0 = i32x4_shuffle::<0, 4, 1, 5>(r[0], r[1]);
        let t1 = i32x4_shuffle::<2, 6, 3, 7>(r[0], r[1]);
        let t2 = i32x4_shuffle::<0, 4, 1, 5>(r[2], r[3]);
        let t3 = i32x4_shuffle::<2, 6, 3, 7>(r[2], r[3]);
        [
            i64x2_shuffle::<0, 2>(t0, t2),
            i64x2_shuffle::<1, 3>(t0, t2),
            i64x2_shuffle::<0, 2>(t1, t3),
            i64x2_shuffle::<1, 3>(t1, t3),
        ]
    }

    #[arcane]
    pub(super) fn wasm4(
        token: Wasm128Token,
        key: Cv,
        flags: u32,
        counter: u64,
        input: &[u8; 4 * 1024],
    ) -> [Cv; 4] {
        let mut cv = [
            u32x4_splat(key[0]),
            u32x4_splat(key[1]),
            u32x4_splat(key[2]),
            u32x4_splat(key[3]),
            u32x4_splat(key[4]),
            u32x4_splat(key[5]),
            u32x4_splat(key[6]),
            u32x4_splat(key[7]),
        ];
        let iv0 = u32x4_splat(IV[0]);
        let iv1 = u32x4_splat(IV[1]);
        let iv2 = u32x4_splat(IV[2]);
        let iv3 = u32x4_splat(IV[3]);
        let lo = w_u32x4(
            counter as u32,
            (counter + 1) as u32,
            (counter + 2) as u32,
            (counter + 3) as u32,
        );
        let hi = w_u32x4(
            (counter >> 32) as u32,
            ((counter + 1) >> 32) as u32,
            ((counter + 2) >> 32) as u32,
            ((counter + 3) >> 32) as u32,
        );
        let blen = u32x4_splat(64);

        for block in 0..16 {
            let f = flags
                | if block == 0 {
                    START
                } else if block == 15 {
                    END
                } else {
                    0
                };
            let fv = u32x4_splat(f);
            let mut r = [u32x4_splat(0); 16];
            for q in 0..4 {
                let row: [v128; 4] = core::array::from_fn(|lane| {
                    let off = lane * 1024 + block * 64 + q * 16;
                    let b: &[u8; 16] = input[off..off + 16].try_into().unwrap();
                    v128_load(b)
                });
                let t = t4x4(token, row);
                r[q * 4] = t[0];
                r[q * 4 + 1] = t[1];
                r[q * 4 + 2] = t[2];
                r[q * 4 + 3] = t[3];
            }

            let mut v = [
                cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7], iv0, iv1, iv2, iv3, lo, hi,
                blen, fv,
            ];

            macro_rules! g {
                ($a:literal, $b:literal, $c:literal, $d:literal, $mx:expr, $my:expr) => {{
                    v[$a] = i32x4_add(i32x4_add(v[$a], v[$b]), $mx);
                    let xd = v128_xor(v[$d], v[$a]);
                    v[$d] = i8x16_shuffle::<2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13>(
                        xd, xd,
                    );
                    v[$c] = i32x4_add(v[$c], v[$d]);
                    let xb = v128_xor(v[$b], v[$c]);
                    v[$b] = v128_or(u32x4_shr(xb, 12), i32x4_shl(xb, 20));
                    v[$a] = i32x4_add(i32x4_add(v[$a], v[$b]), $my);
                    let xd2 = v128_xor(v[$d], v[$a]);
                    v[$d] = i8x16_shuffle::<1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12>(
                        xd2, xd2,
                    );
                    v[$c] = i32x4_add(v[$c], v[$d]);
                    let xb2 = v128_xor(v[$b], v[$c]);
                    v[$b] = v128_or(u32x4_shr(xb2, 7), i32x4_shl(xb2, 25));
                }};
            }
            macro_rules! round {
                ($m0:expr, $m1:expr, $m2:expr, $m3:expr, $m4:expr, $m5:expr, $m6:expr, $m7:expr,
                 $m8:expr, $m9:expr, $m10:expr, $m11:expr, $m12:expr, $m13:expr, $m14:expr, $m15:expr) => {{
                    g!(0, 4, 8, 12, $m0, $m1);
                    g!(1, 5, 9, 13, $m2, $m3);
                    g!(2, 6, 10, 14, $m4, $m5);
                    g!(3, 7, 11, 15, $m6, $m7);
                    g!(0, 5, 10, 15, $m8, $m9);
                    g!(1, 6, 11, 12, $m10, $m11);
                    g!(2, 7, 8, 13, $m12, $m13);
                    g!(3, 4, 9, 14, $m14, $m15);
                }};
            }

            blake3_7rounds!(r, round);

            for i in 0..8 {
                cv[i] = v128_xor(v[i], v[i + 8]);
            }
        }

        let lo4 = t4x4(token, [cv[0], cv[1], cv[2], cv[3]]);
        let hi4 = t4x4(token, [cv[4], cv[5], cv[6], cv[7]]);
        let mut out = [[0u32; 8]; 4];
        for lane in 0..4 {
            let mut a = [0u32; 4];
            let mut b = [0u32; 4];
            v128_store(&mut a, lo4[lane]);
            v128_store(&mut b, hi4[lane]);
            out[lane][..4].copy_from_slice(&a);
            out[lane][4..].copy_from_slice(&b);
        }
        out
    }
}

/// Streaming unkeyed BLAKE3-256 state.
#[derive(Clone)]
pub(crate) struct Blake3 {
    stack: [Cv; 54],
    depth: usize,
    chunks: u64,
    buf: [u8; 1024],
    used: usize,
    pending: Option<Cv>,
}

impl Blake3 {
    pub(crate) fn new() -> Self {
        Self {
            stack: [[0; 8]; 54],
            depth: 0,
            chunks: 0,
            buf: [0; 1024],
            used: 0,
            pending: None,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.depth = 0;
        self.chunks = 0;
        self.used = 0;
        self.pending = None;
    }

    /// One-shot unkeyed BLAKE3-256 digest with a zero-allocation stack path for
    /// single-chunk inputs (`<= 1024` bytes).
    pub(crate) fn digest(input: &[u8]) -> [u8; 32] {
        if input.len() <= 1024 {
            return Self::chunk(0, input).root32();
        }
        let mut h = Self::new();
        // A slice in memory cannot exceed 2^64 - 1 bytes.
        let _ = h.update(input);
        h.finish()
    }

    /// Parallel one-shot unkeyed BLAKE3-256 over `crate::par::par_map`,
    /// respecting `imij`'s explicit thread count, `no_std`, and WASM Web Worker
    /// pools without spawning an external global thread pool.
    #[allow(dead_code)]
    pub(crate) fn digest_parallel(input: &[u8], threads: usize) -> [u8; 32] {
        let subtrees = input.len() / PAR_SUBTREE_BYTES;
        if threads <= 1 || subtrees < 2 {
            return Self::digest(input);
        }
        let workers = crate::par::worker_count(threads, subtrees);
        if workers <= 1 {
            return Self::digest(input);
        }
        let tail = &input[subtrees * PAR_SUBTREE_BYTES..];
        let items: alloc::vec::Vec<(u64, &[u8; PAR_SUBTREE_BYTES])> = (0..subtrees)
            .map(|s| {
                let off = s * PAR_SUBTREE_BYTES;
                let slice: &[u8; PAR_SUBTREE_BYTES] =
                    input[off..off + PAR_SUBTREE_BYTES].try_into().unwrap();
                ((s * PAR_SUBTREE_CHUNKS) as u64, slice)
            })
            .collect();
        let cvs = crate::par::par_map(items, workers, |_, (counter, block)| {
            Self::subtree_cv(counter, block)
        });

        let mut h = Self::new();
        let n_push = if tail.is_empty() {
            subtrees - 1
        } else {
            subtrees
        };
        for &cv in &cvs[..n_push] {
            h.push_subtree_256(cv);
        }
        if tail.is_empty() {
            h.pending = Some(cvs[subtrees - 1]);
        } else {
            let _ = h.update(tail);
        }
        h.finish()
    }

    /// Compute the single non-root chaining value of an aligned 256-chunk
    /// (256 KiB) subtree starting at chunk index `base_counter`.
    fn subtree_cv(base_counter: u64, block: &[u8; PAR_SUBTREE_BYTES]) -> Cv {
        let mut stack = [[0u32; 8]; 9];
        let mut depth = 0usize;
        let mut count = 0u32;
        let mut push_local = |mut cv: Cv| {
            count += 1;
            for _ in 0..count.trailing_zeros() {
                depth -= 1;
                cv = Self::parent(stack[depth], cv).chaining();
            }
            stack[depth] = cv;
            depth += 1;
        };

        let mut input: &[u8] = block;
        let mut counter = base_counter;
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            use archmage::prelude::*;
            #[cfg(feature = "avx512")]
            if let Some(token) = X64V4Token::summon() {
                while let Some((group, rest)) = input.split_first_chunk::<{ 16 * 1024 }>() {
                    for cv in simd_x86::chunks16(token, IV, 0, counter, group) {
                        push_local(cv);
                    }
                    counter += 16;
                    input = rest;
                }
            }
            if !input.is_empty()
                && let Some(token) = X64V3Token::summon()
            {
                while let Some((group, rest)) = input.split_first_chunk::<{ 8 * 1024 }>() {
                    for cv in simd_x86::chunks8(token, IV, 0, counter, group) {
                        push_local(cv);
                    }
                    counter += 8;
                    input = rest;
                }
            }
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        {
            use archmage::prelude::*;
            if let Some(token) = NeonToken::summon() {
                while let Some((group, rest)) = input.split_first_chunk::<{ 4 * 1024 }>() {
                    for cv in simd_neon::neon4(token, IV, 0, counter, group) {
                        push_local(cv);
                    }
                    counter += 4;
                    input = rest;
                }
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use archmage::prelude::*;
            if let Some(token) = Wasm128Token::summon() {
                while let Some((group, rest)) = input.split_first_chunk::<{ 4 * 1024 }>() {
                    for cv in simd_wasm::wasm4(token, IV, 0, counter, group) {
                        push_local(cv);
                    }
                    counter += 4;
                    input = rest;
                }
            }
        }
        while let Some((chunk, rest)) = input.split_first_chunk::<1024>() {
            push_local(Self::chunk(counter, chunk).chaining());
            counter += 1;
            input = rest;
        }
        debug_assert_eq!(depth, 1);
        stack[0]
    }

    fn push_subtree_256(&mut self, mut cv: Cv) {
        debug_assert_eq!(self.chunks % PAR_SUBTREE_CHUNKS as u64, 0);
        debug_assert_eq!(self.used, 0);
        debug_assert!(self.pending.is_none());
        let subtree_num = (self.chunks / PAR_SUBTREE_CHUNKS as u64) + 1;
        self.chunks += PAR_SUBTREE_CHUNKS as u64;
        for _ in 0..subtree_num.trailing_zeros() {
            self.depth -= 1;
            cv = Self::parent(self.stack[self.depth], cv).chaining();
        }
        self.stack[self.depth] = cv;
        self.depth += 1;
    }

    fn parent(left: Cv, right: Cv) -> Node {
        let mut block = [0; 16];
        block[..8].copy_from_slice(&left);
        block[8..].copy_from_slice(&right);
        Node {
            cv: IV,
            block,
            counter: 0,
            len: 64,
            flags: PARENT,
        }
    }

    fn leaf(&self) -> Node {
        Self::chunk(self.chunks, &self.buf[..self.used])
    }

    #[inline(never)]
    fn chunk(counter: u64, mut rest: &[u8]) -> Node {
        let mut cv = IV;
        let mut flags = START;
        while rest.len() > 64 {
            cv = Node {
                cv,
                block: words(&rest[..64]),
                counter,
                len: 64,
                flags,
            }
            .chaining();
            rest = &rest[64..];
            flags = 0;
        }
        let mut last = [0; 64];
        last[..rest.len()].copy_from_slice(rest);
        Node {
            cv,
            block: words(&last),
            counter,
            len: rest.len() as u32,
            flags: flags | END,
        }
    }

    fn push(&mut self, mut cv: Cv) {
        self.chunks += 1;
        for _ in 0..self.chunks.trailing_zeros() {
            self.depth -= 1;
            cv = Self::parent(self.stack[self.depth], cv).chaining();
        }
        self.stack[self.depth] = cv;
        self.depth += 1;
    }

    pub(crate) fn update(&mut self, mut input: &[u8]) -> Result<(), Error> {
        if input.is_empty() {
            return Ok(());
        }
        let total = self
            .chunks
            .saturating_mul(1024)
            .saturating_add(self.used as u64);
        if total.checked_add(input.len() as u64).is_none() {
            return Err(Error::TooLarge);
        }
        if let Some(cv) = self.pending.take() {
            self.push(cv);
            self.used = 0;
        }
        if self.used > 0 {
            let take = input.len().min(1024 - self.used);
            self.buf[self.used..self.used + take].copy_from_slice(&input[..take]);
            self.used += take;
            input = &input[take..];
            if input.is_empty() {
                return Ok(());
            }
            self.push(self.leaf().chaining());
            self.used = 0;
        }
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))]
        {
            use archmage::prelude::*;
            macro_rules! batch {
                ($token:ident, $fun:path, $n:literal) => {
                    if input.len() >= $n * 1024
                        && let Some(token) = $token::summon()
                    {
                        while let Some((group, rest)) = input.split_first_chunk::<{ $n * 1024 }>() {
                            let results = $fun(token, IV, 0, self.chunks, group);
                            for (i, cv) in results.into_iter().enumerate() {
                                if i == $n - 1 && rest.is_empty() {
                                    self.pending = Some(cv);
                                    self.used = 1024;
                                    return Ok(());
                                }
                                self.push(cv);
                            }
                            input = rest;
                        }
                    }
                };
            }
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
            batch!(X64V4Token, simd_x86::chunks16, 16);
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                batch!(X64V3Token, simd_x86::chunks8, 8);
                batch!(X64V3Token, simd_x86::chunks4, 4);
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ))]
            batch!(NeonToken, simd_neon::neon4, 4);
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            batch!(Wasm128Token, simd_wasm::wasm4, 4);
        }
        while input.len() > 1024 {
            self.push(Self::chunk(self.chunks, &input[..1024]).chaining());
            input = &input[1024..];
        }
        self.buf[..input.len()].copy_from_slice(input);
        self.used = input.len();
        Ok(())
    }

    pub(crate) fn finish(&self) -> [u8; 32] {
        let mut left = self.stack[..self.depth].iter().rev();
        let mut root = match self.pending {
            Some(cv) => Self::parent(*left.next().unwrap(), cv),
            None => self.leaf(),
        };
        for &cv in left {
            root = Self::parent(cv, root.chaining());
        }
        root.root32()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{format, vec::Vec};

    const OFFICIAL_VECTORS: [(usize, &str); 35] = [
        (
            0,
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        ),
        (
            1,
            "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
        ),
        (
            2,
            "7b7015bb92cf0b318037702a6cdd81dee41224f734684c2c122cd6359cb1ee63",
        ),
        (
            3,
            "e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f",
        ),
        (
            4,
            "f30f5ab28fe047904037f77b6da4fea1e27241c5d132638d8bedce9d40494f32",
        ),
        (
            5,
            "b40b44dfd97e7a84a996a91af8b85188c66c126940ba7aad2e7ae6b385402aa2",
        ),
        (
            6,
            "06c4e8ffb6872fad96f9aaca5eee1553eb62aed0ad7198cef42e87f6a616c844",
        ),
        (
            7,
            "3f8770f387faad08faa9d8414e9f449ac68e6ff0417f673f602a646a891419fe",
        ),
        (
            8,
            "2351207d04fc16ade43ccab08600939c7c1fa70a5c0aaca76063d04c3228eaeb",
        ),
        (
            63,
            "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b",
        ),
        (
            64,
            "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
        ),
        (
            65,
            "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee",
        ),
        (
            127,
            "d81293fda863f008c09e92fc382a81f5a0b4a1251cba1634016a0f86a6bd640d",
        ),
        (
            128,
            "f17e570564b26578c33bb7f44643f539624b05df1a76c81f30acd548c44b45ef",
        ),
        (
            129,
            "683aaae9f3c5ba37eaaf072aed0f9e30bac0865137bae68b1fde4ca2aebdcb12",
        ),
        (
            1023,
            "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11",
        ),
        (
            1024,
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
        ),
        (
            1025,
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
        ),
        (
            2048,
            "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
        ),
        (
            2049,
            "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030",
        ),
        (
            3072,
            "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2",
        ),
        (
            3073,
            "7124b49501012f81cc7f11ca069ec9226cecb8a2c850cfe644e327d22d3e1cd3",
        ),
        (
            4096,
            "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969",
        ),
        (
            4097,
            "9b4052b38f1c5fc8b1f9ff7ac7b27cd242487b3d890d15c96a1c25b8aa0fb995",
        ),
        (
            5120,
            "9cadc15fed8b5d854562b26a9536d9707cadeda9b143978f319ab34230535833",
        ),
        (
            5121,
            "628bd2cb2004694adaab7bbd778a25df25c47b9d4155a55f8fbd79f2fe154cff",
        ),
        (
            6144,
            "3e2e5b74e048f3add6d21faab3f83aa44d3b2278afb83b80b3c35164ebeca205",
        ),
        (
            6145,
            "f1323a8631446cc50536a9f705ee5cb619424d46887f3c376c695b70e0f0507f",
        ),
        (
            7168,
            "61da957ec2499a95d6b8023e2b0e604ec7f6b50e80a9678b89d2628e99ada77a",
        ),
        (
            7169,
            "a003fc7a51754a9b3c7fae0367ab3d782dccf28855a03d435f8cfe74605e7817",
        ),
        (
            8192,
            "aae792484c8efe4f19e2ca7d371d8c467ffb10748d8a5a1ae579948f718a2a63",
        ),
        (
            8193,
            "bab6c09cb8ce8cf459261398d2e7aef35700bf488116ceb94a36d0f5f1b7bc3b",
        ),
        (
            16384,
            "f875d6646de28985646f34ee13be9a576fd515f76b5b0a26bb324735041ddde4",
        ),
        (
            31744,
            "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47",
        ),
        (
            102400,
            "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085",
        ),
    ];

    fn hex(bytes: &[u8; 32]) -> alloc::string::String {
        let mut s = alloc::string::String::with_capacity(64);
        for b in bytes {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    #[test]
    fn official_blake3_vectors_and_streaming_splits() {
        let data: Vec<u8> = (0..102_400).map(|i| (i % 251) as u8).collect();
        for &(len, expected) in &OFFICIAL_VECTORS {
            let input = &data[..len];
            assert_eq!(hex(&Blake3::digest(input)), expected, "one-shot len={len}");
            let mut h = Blake3::new();
            h.update(input).unwrap();
            assert_eq!(hex(&h.finish()), expected, "bulk stream len={len}");
            h.reset();
            for chunk in input.chunks(63) {
                h.update(chunk).unwrap();
                let _ = h.finish();
            }
            assert_eq!(hex(&h.finish()), expected, "chunk63 len={len}");
        }
        // Multi-chunk exact batch boundaries + reset reuse.
        let mut h = Blake3::new();
        for split in [1, 63, 1024, 4096, 8192, 16384, 31744] {
            h.reset();
            for part in data[..65536].chunks(split) {
                h.update(part).unwrap();
            }
            let expected = Blake3::digest(&data[..65536]);
            assert_eq!(h.finish(), expected, "split={split}");
        }
    }

    #[test]
    fn parallel_subtrees_match_serial_across_all_boundaries() {
        let max = 1_310_720 + 17_000;
        let data: Vec<u8> = (0..max).map(|i| ((i * 73) ^ (i >> 5)) as u8).collect();
        for &len in &[
            0,
            1,
            1024,
            65_536,
            262_143,
            262_144,
            262_145,
            524_287,
            524_288,
            524_289,
            524_288 + 16_384,
            786_432,
            786_432 + 1,
            1_048_576,
            1_048_576 + 1024,
            1_310_720,
            max,
        ] {
            let serial = Blake3::digest(&data[..len]);
            let par = Blake3::digest_parallel(&data[..len], 8);
            assert_eq!(par, serial, "parallel mismatch at len={len}");
        }
    }

    #[test]
    fn synthetic_high_chunk_counters_and_overflow_rejection() {
        let input = [0x93u8; 16 * 1024];
        for chunks in [(1u64 << 32) - 3, (1u64 << 54) - 17] {
            let make = || {
                let mut h = Blake3::new();
                h.chunks = chunks;
                h.depth = chunks.count_ones() as usize;
                h
            };
            let mut bulk = make();
            bulk.update(&input).unwrap();
            let mut serial = make();
            for part in input.chunks(1024) {
                serial.update(part).unwrap();
            }
            assert_eq!(bulk.finish(), serial.finish());
            bulk.update(&input[..1023]).unwrap();
            serial.update(&input[..1023]).unwrap();
            assert_eq!(bulk.finish(), serial.finish());
        }
        let mut overflow = Blake3::new();
        overflow.chunks = (1u64 << 54) - 1;
        overflow.depth = 54;
        assert!(matches!(overflow.update(&[0; 1024]), Err(Error::TooLarge)));
    }

    #[test]
    fn simd_tier_permutations_match_official_vectors() {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
        let data: Vec<u8> = (0..102_400).map(|i| (i % 251) as u8).collect();
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            for &(len, expected) in &OFFICIAL_VECTORS {
                assert_eq!(
                    hex(&Blake3::digest(&data[..len])),
                    expected,
                    "perm={perm} len={len}"
                );
            }
            let par = Blake3::digest_parallel(&data, 4);
            assert_eq!(par, Blake3::digest(&data), "par perm={perm}");
        });
        assert!(report.permutations_run >= 1);
    }
}
