//! Pure safe-Rust (`#![forbid(unsafe_code)]`, `#![no_std]`) unkeyed BLAKE3-256
//! for public IMI content integrity (`cSUM`, `pSUM`, frame references, scoped
//! checks, and archive digests).
//!
//! This module is scoped strictly to public content integrity — not keyed MACs,
//! secret-bearing cryptography, or formal constant-time / state-erasure claims.
//! Callers requiring FIPS-validated modules, hardware-accelerated SHA-NI/asm,
//! or secret-bearing cryptography should inject an external [`crate::HashProvider`].

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
use archmage::prelude::*;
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

macro_rules! scalar_rot {
    ($x:expr, $n:literal) => {
        W($x.0.rotate_right($n))
    };
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
macro_rules! vector_rot {
    ($x:expr, $n:literal) => {
        ($x.shr_logical_const::<$n>() | $x.shl_const::<{ 32 - $n }>())
    };
}

macro_rules! rounds {
    ($v:ident, $m:ident, $rot:ident) => {{
        macro_rules! g {
            ($a:literal, $b:literal, $c:literal, $d:literal, $x:literal, $y:literal) => {{
                let (mut a, mut b, mut c, mut d) = ($v[$a], $v[$b], $v[$c], $v[$d]);
                a = a + b + $m[$x];
                d = $rot!((d ^ a), 16);
                c += d;
                b = $rot!((b ^ c), 12);
                a = a + b + $m[$y];
                d = $rot!((d ^ a), 8);
                c += d;
                b = $rot!((b ^ c), 7);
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
        rounds!(v, m, scalar_rot);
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

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
mod simd {
    use super::*;

    macro_rules! parallel {
        ($name:ident, $token:ident, $vec:ident, $n:literal) => {
            #[attune(wrap)]
            pub(super) fn $name(
                token: $token,
                key: Cv,
                flags: u32,
                counter: u64,
                input: &[u8; $n * 1024],
            ) -> [Cv; $n] {
                use magetypes::simd::generic::$vec as V;
                let splat = |x| V::splat_t(token, x);
                let lo =
                    V::from_array_t(token, core::array::from_fn(|i| (counter + i as u64) as u32));
                let hi = V::from_array_t(
                    token,
                    core::array::from_fn(|i| ((counter + i as u64) >> 32) as u32),
                );
                let mut cv = key.map(splat);
                for block in 0..16 {
                    let f = flags
                        | if block == 0 {
                            START
                        } else if block == 15 {
                            END
                        } else {
                            0
                        };
                    let mut v = [splat(0); 16];
                    v[..8].copy_from_slice(&cv);
                    v[8..12].copy_from_slice(&IV.map(splat)[..4]);
                    v[12..].copy_from_slice(&[lo, hi, splat(64), splat(f)]);
                    let mut m: [_; 16] = core::array::from_fn(|w| {
                        V::from_array_t(
                            token,
                            core::array::from_fn(|lane| {
                                let i = lane * 1024 + block * 64 + w * 4;
                                u32::from_le_bytes(input[i..i + 4].try_into().unwrap())
                            }),
                        )
                    });
                    rounds!(v, m, vector_rot);
                    cv = core::array::from_fn(|i| v[i] ^ v[i + 8]);
                }
                let rows = cv.map(|w| w.to_array());
                core::array::from_fn(|i| core::array::from_fn(|j| rows[j][i]))
            }
        };
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    parallel!(chunks16, X64V4Token, u32x16, 16);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    parallel!(chunks8, X64V3Token, u32x8, 8);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    parallel!(chunks4, X64V3Token, u32x4, 4);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    parallel!(neon4, NeonToken, u32x4, 4);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    parallel!(wasm4, Wasm128Token, u32x4, 4);
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
use simd::*;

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
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ))]
        {
            macro_rules! batch {
                ($token:ident, $fun:ident, $n:literal) => {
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
            batch!(X64V4Token, chunks16, 16);
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                batch!(X64V3Token, chunks8, 8);
                batch!(X64V3Token, chunks4, 4);
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            batch!(NeonToken, neon4, 4);
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            batch!(Wasm128Token, wasm4, 4);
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
        });
        assert!(report.permutations_run >= 1);
    }
}
