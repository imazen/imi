// Copyright 2026 MinIO Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Safe MinLZ block encoders.
//!
//! This is a `#![forbid(unsafe_code)]` port of minlz-rs' classic SuperFast and
//! Fastest encoders and of its two fast SIMD-block encoders. Output is intended
//! to be byte-identical to upstream minio-minlz at revision
//! `9b77da205298da13908227deef36f4a798e0b416`.

mod classic_l0;
mod classic_l1;
mod emit;
mod format;
mod hash;
mod load_store;
mod simd;

pub(crate) use simd::Knobs as SimdKnobs;

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::Error;

use super::MAX_BLOCK_SIZE;

/// Compression levels supported by the safe port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Level {
    /// Classic MinLZ block, upstream `LevelSuperFast` (-1).
    SuperFast,
    /// Classic MinLZ block, upstream `LevelFastest` (1).
    Fastest,
    /// SIMD MinLZ v1.1 block, upstream `LevelSuperFastSimd` (4).
    SuperFastSimd,
    /// SIMD MinLZ v1.1 block, upstream `LevelFastestSimd` (5).
    FastestSimd,
    /// SIMD MinLZ v1.1 block, upstream `LevelSmallestSimd` (7).
    SmallestSimd,
    /// SIMD MinLZ v1.1 block, upstream `LevelUltraSimd` (9).
    UltraSimd,
}

/// Spare bytes the encoders get past `max_encoded_len`, as upstream.
const ENCODE_SLACK: usize = 16;

/// Reusable hash tables shared by the classic and SIMD fast parser tiers.
pub(crate) struct Tables {
    pub(crate) u32_13: Box<[u32; 1 << 13]>,
    pub(crate) u32_15: Box<[u32; 1 << 15]>,
    pub(crate) u16_10: Box<[u16; 1 << 10]>,
    pub(crate) u16_12: Box<[u16; 1 << 12]>,
    pub(crate) u16_13: Box<[u16; 1 << 13]>,
    pub(crate) u16_14: Box<[u16; 1 << 14]>,
}

impl Tables {
    fn new() -> Result<Box<Self>, Error> {
        Ok(Box::new(Self {
            u32_13: alloc_array()?,
            u32_15: alloc_array()?,
            u16_10: alloc_array()?,
            u16_12: alloc_array()?,
            u16_13: alloc_array()?,
            u16_14: alloc_array()?,
        }))
    }
}

/// Allocates a zero/default boxed array without first constructing it on the
/// stack. Reservation is fallible; the length fill cannot allocate afterwards.
pub(crate) fn alloc_array<T: Clone + Default, const N: usize>() -> Result<Box<[T; N]>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(N).map_err(|_| Error::TooLarge)?;
    v.resize(N, T::default());
    match v.into_boxed_slice().try_into() {
        Ok(b) => Ok(b),
        Err(_) => Err(Error::TooLarge),
    }
}

#[inline]
fn max_encoded_len(n: usize) -> Option<usize> {
    if n > MAX_BLOCK_SIZE {
        None
    } else if n == 0 {
        Some(1)
    } else {
        Some(n + 2)
    }
}

#[inline]
pub(crate) fn encoded_reserve_len(n: usize) -> Option<usize> {
    max_encoded_len(n)?.checked_add(ENCODE_SLACK)
}

/// Reusable safe MinLZ block encoder. Scratch and hash tables are allocated
/// lazily on first use and then retained across calls.
pub(crate) struct Encoder {
    tables: Option<Box<Tables>>,
    simd_scratch: Option<Box<simd::Scratch>>,
    simd_knobs: simd::Knobs,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    pub(crate) fn new() -> Self {
        Self {
            tables: None,
            simd_scratch: None,
            simd_knobs: simd::Knobs::default(),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn with_simd_knobs(mut self, knobs: simd::Knobs) -> Self {
        self.simd_knobs = knobs;
        self
    }

    pub(crate) fn set_simd_knobs(&mut self, knobs: simd::Knobs) {
        self.simd_knobs = knobs;
    }

    /// Appends one MinLZ v1.1 block for `src` to `dst`, byte-identically to
    /// upstream `block::encode`/`append_encoded`, including the literal-block
    /// fallback for small or incompressible inputs.
    pub(crate) fn encode_block<F>(
        &mut self,
        dst: &mut Vec<u8>,
        src: &[u8],
        level: Level,
        check: F,
    ) -> Result<(), Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        self.encode_block_impl::<F, true, false>(dst, src, level, check)
    }

    /// Same as [`Encoder::encode_block`], but tightens the MinLZ v1.1 SIMD
    /// block's `chunk_limit` header byte (`block[0] & 7`) to the smallest
    /// power-of-two `1024 << k` covering the block's largest emitted chunk.
    /// Produces 100% standard MinLZ v1.1 output at zero extra wire bytes so
    /// decoders can size chunk buffers down for small blocks.
    pub(crate) fn encode_block_tight<F>(
        &mut self,
        dst: &mut Vec<u8>,
        src: &[u8],
        level: Level,
        check: F,
    ) -> Result<(), Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        self.encode_block_impl::<F, true, true>(dst, src, level, check)
    }

    /// Encodes without cancellation checks. This is the same output as
    /// [`Encoder::encode_block`] with a callback that never stops; keeping the
    /// branch a compile-time constant leaves no cancellation machinery in the
    /// hot parser loops of the parity hook.
    pub(crate) fn encode_block_no_cancel(
        &mut self,
        dst: &mut Vec<u8>,
        src: &[u8],
        level: Level,
    ) -> Result<(), Error> {
        self.encode_block_impl::<_, false, false>(dst, src, level, || Ok(()))
    }

    fn encode_block_impl<F, const CANCEL: bool, const TIGHT: bool>(
        &mut self,
        dst: &mut Vec<u8>,
        src: &[u8],
        level: Level,
        mut check: F,
    ) -> Result<(), Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        check()?;
        let max = max_encoded_len(src.len()).ok_or(Error::TooLarge)?;
        if dst.is_empty() {
            dst.try_reserve_exact(max + ENCODE_SLACK)
                .map_err(|_| Error::TooLarge)?;
        } else {
            dst.try_reserve(max + ENCODE_SLACK)
                .map_err(|_| Error::TooLarge)?;
        }

        let start = dst.len();
        if src.len() < format::MIN_NON_LITERAL_BLOCK_SIZE {
            encode_uncompressed(dst, src);
            return Ok(());
        }

        dst.push(0);
        dst.resize(start + max + ENCODE_SLACK, 0);
        let n = match self.encode_body::<F, CANCEL, TIGHT>(
            &mut dst[start + 1..],
            src,
            level,
            &mut check,
        ) {
            Ok(n) => n,
            Err(e) => {
                dst.truncate(start);
                return Err(e);
            }
        };
        if n > 0 {
            dst.truncate(start + 1 + n);
        } else {
            dst.truncate(start);
            encode_uncompressed(dst, src);
        }
        Ok(())
    }

    fn encode_body<F, const CANCEL: bool, const TIGHT: bool>(
        &mut self,
        dst: &mut [u8],
        src: &[u8],
        level: Level,
        check: &mut F,
    ) -> Result<usize, Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        if self.tables.is_none() {
            self.tables = Some(Tables::new()?);
        }
        let room = dst.len() - ENCODE_SLACK;
        let tables = self.tables.as_deref_mut().expect("tables just allocated");
        match level {
            Level::SuperFast | Level::Fastest => {
                let h = format::put_uvarint_at(dst, src.len() as u64);
                let n = if level == Level::SuperFast {
                    classic_l0::encode_block::<F, CANCEL>(
                        &mut dst[h..],
                        src,
                        &mut tables.u32_13,
                        &mut tables.u16_12,
                        check,
                    )?
                } else {
                    classic_l1::encode_block::<F, CANCEL>(
                        &mut dst[h..],
                        src,
                        &mut tables.u32_15,
                        &mut tables.u16_10,
                        &mut tables.u16_13,
                        check,
                    )?
                };
                Ok(if n > 0 && h + n <= room { h + n } else { 0 })
            }
            Level::SuperFastSimd | Level::FastestSimd | Level::SmallestSimd | Level::UltraSimd => {
                if self.simd_scratch.is_none() {
                    self.simd_scratch = Some(simd::Scratch::new()?);
                }
                let scratch = self
                    .simd_scratch
                    .as_deref_mut()
                    .expect("scratch just allocated");
                let level = match level {
                    Level::SuperFastSimd => simd::LEVEL_SUPER_FAST,
                    Level::FastestSimd => simd::LEVEL_FASTEST,
                    Level::SmallestSimd => simd::LEVEL_SMALLEST,
                    Level::UltraSimd => simd::LEVEL_ULTRA,
                    _ => unreachable!(),
                };
                simd::encode_block_simd_knobs::<F, CANCEL, TIGHT>(
                    &mut dst[..room],
                    src,
                    level,
                    self.simd_knobs,
                    scratch,
                    tables,
                    check,
                )
            }
        }
    }
}

fn encode_uncompressed(dst: &mut Vec<u8>, src: &[u8]) {
    if src.is_empty() {
        dst.push(0);
        return;
    }
    dst.push(0);
    dst.push(0);
    dst.extend_from_slice(src);
}

#[cfg(test)]
mod tests {
    use super::{Encoder, Level};
    use crate::Error;
    use crate::v4::minlz::Decoder;

    fn xorshift_bytes(n: usize, mut x: u64) -> Vec<u8> {
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 32) as u8
            })
            .collect()
    }

    fn xxh_hex(bytes: &[u8]) -> String {
        format!("{:032x}", xxhash_rust::xxh3::xxh3_128(bytes))
    }

    fn period_bytes(n: usize, period: usize) -> Vec<u8> {
        (0..n).map(|i| (i % period) as u8).collect()
    }

    #[test]
    fn oracle_derived_golden_hashes() {
        // XXH3-128 hashes of upstream minio-minlz 9b77da2 output for these
        // deterministic parity inputs. They pin byte-exactness independently
        // of the oracle crate used by tools/minlz-parity.
        let cases: [(Vec<u8>, [(&str, &str); 4]); 4] = [
            (
                xorshift_bytes(65536, 0xabcdef),
                [
                    ("superfast", "83ebd27aeeebe2fd93f0f3da00717054"),
                    ("fastest", "83ebd27aeeebe2fd93f0f3da00717054"),
                    ("superfast-simd", "83ebd27aeeebe2fd93f0f3da00717054"),
                    ("fastest-simd", "83ebd27aeeebe2fd93f0f3da00717054"),
                ],
            ),
            (
                xorshift_bytes(65537, 0xabcdef),
                [
                    ("superfast", "c89d174316c682ab6dcd6680a0755d81"),
                    ("fastest", "c89d174316c682ab6dcd6680a0755d81"),
                    ("superfast-simd", "c89d174316c682ab6dcd6680a0755d81"),
                    ("fastest-simd", "c89d174316c682ab6dcd6680a0755d81"),
                ],
            ),
            (
                vec![0u8; 65536],
                [
                    ("superfast", "2ec26419601b9421972ea0781804493e"),
                    ("fastest", "2ec26419601b9421972ea0781804493e"),
                    ("superfast-simd", "a1e6e16b12ce22c4a7215eda026c9f21"),
                    ("fastest-simd", "54a4e8e54b2b1b3d22ec76351a63fa41"),
                ],
            ),
            (
                period_bytes(262144, 7),
                [
                    ("superfast", "9e0ea17f31f0b647561d8443d520cd96"),
                    ("fastest", "e9874bfa20ad096a4ccd4537bff9a31e"),
                    ("superfast-simd", "363ae959edb2cdfa8d9ec56b452c1ff4"),
                    ("fastest-simd", "aa9dd96195d677a196cdbe686c07af88"),
                ],
            ),
        ];
        let levels = [
            Level::SuperFast,
            Level::Fastest,
            Level::SuperFastSimd,
            Level::FastestSimd,
        ];
        for (src, expected) in cases {
            for (level, (level_name, hash)) in levels.iter().zip(expected) {
                let mut enc = Vec::new();
                Encoder::new()
                    .encode_block(&mut enc, &src, *level, || Ok(()))
                    .unwrap();
                assert_eq!(xxh_hex(&enc), hash, "{level_name} len {}", src.len());
            }
        }
    }

    #[test]
    fn cancellation_is_input_progress_bounded() {
        let src = vec![0u8; 1 << 20];
        for level in [
            Level::SuperFast,
            Level::Fastest,
            Level::SuperFastSimd,
            Level::FastestSimd,
        ] {
            let mut calls = 0usize;
            let mut enc = Vec::new();
            Encoder::new()
                .encode_block(&mut enc, &src, level, || {
                    calls += 1;
                    Ok(())
                })
                .unwrap();
            // One MiB crosses the 256, 512 and 768 KiB input boundaries; the
            // initial check is in addition to those progress checks.
            assert!(
                calls >= 4,
                "level {level:?} made only {calls} cancellation checks"
            );
        }
    }

    #[test]
    fn warm_encode_does_not_allocate() {
        let src = period_bytes(200_000, 251);
        for level in [
            Level::SuperFast,
            Level::Fastest,
            Level::SuperFastSimd,
            Level::FastestSimd,
        ] {
            let mut enc = Encoder::new();
            let mut dst = Vec::new();
            enc.encode_block_no_cancel(&mut dst, &src, level).unwrap();
            dst.clear();
            let stats = allocation_counter::measure(|| {
                enc.encode_block_no_cancel(&mut dst, &src, level).unwrap();
            });
            assert_eq!(
                stats.count_total, 0,
                "warm {level:?} encode allocated {} times / {} bytes",
                stats.count_total, stats.bytes_total
            );
        }
    }

    #[test]
    fn cancellation_error_restores_destination() {
        let src = vec![0u8; 1 << 20];
        for level in [
            Level::SuperFast,
            Level::Fastest,
            Level::SuperFastSimd,
            Level::FastestSimd,
        ] {
            let mut calls = 0usize;
            let mut enc = b"kept".to_vec();
            let err = Encoder::new()
                .encode_block(&mut enc, &src, level, || {
                    calls += 1;
                    if calls == 2 {
                        Err(Error::Cancelled)
                    } else {
                        Ok(())
                    }
                })
                .unwrap_err();
            assert!(matches!(err, Error::Cancelled));
            assert_eq!(enc, b"kept");
        }
    }

    #[test]
    fn smoke_roundtrip_all_levels() {
        let mut cases = vec![
            Vec::new(),
            b"x".to_vec(),
            b"0123456789abcdef".to_vec(),
            vec![0u8; 100_000],
            xorshift_bytes(100_000, 0x1234_5678_9abc_def0),
        ];
        let mut pattern = Vec::new();
        while pattern.len() < 150_000 {
            pattern.extend_from_slice(b"planar green delta planar green delta");
        }
        pattern.truncate(150_000);
        cases.push(pattern);

        for src in cases {
            for level in [
                Level::SuperFast,
                Level::Fastest,
                Level::SuperFastSimd,
                Level::FastestSimd,
            ] {
                let mut enc = Vec::new();
                Encoder::new()
                    .encode_block(&mut enc, &src, level, || Ok(()))
                    .unwrap();
                let mut dec = Vec::new();
                Decoder::new().decode(&mut dec, &enc).unwrap();
                assert_eq!(dec, src, "level {level:?}, len {}", src.len());
            }
        }
    }

    #[test]
    fn tight_chunk_limit_shrinks_small_block_header_and_roundtrips_exact() {
        for &len in &[48 * 1024usize, 96 * 1024] {
            let mut src = Vec::with_capacity(len);
            for i in 0..len {
                src.push(((i / 17) ^ (i % 13)) as u8);
            }
            for level in [Level::SuperFastSimd, Level::FastestSimd] {
                let mut enc_std = Vec::new();
                let mut enc_tight = Vec::new();
                Encoder::new()
                    .encode_block(&mut enc_std, &src, level, || Ok(()))
                    .unwrap();
                Encoder::new()
                    .encode_block_tight(&mut enc_tight, &src, level, || Ok(()))
                    .unwrap();
                assert_eq!(
                    enc_tight.len(),
                    enc_std.len(),
                    "zero-byte-cost length mismatch ({level:?}, {len})"
                );
                // Decode both to verify bit-exact roundtrip.
                let mut dec = Vec::new();
                Decoder::new().decode(&mut dec, &enc_tight).unwrap();
                assert_eq!(dec, src, "tight roundtrip ({level:?}, {len})");
                // Parse MinLZ SIMD block header: skip leading 0x00 indicator + uvarint header.
                let mut p = 1usize;
                while enc_tight[p] & 0x80 != 0 {
                    p += 1;
                }
                let k_std = enc_std[p + 1] & 7;
                let k_tight = enc_tight[p + 1] & 7;
                assert_eq!(k_std, 5);
                assert!(
                    k_tight < 5,
                    "expected tightened chunk_limit < 5 for {len}B ({level:?}), got {k_tight}"
                );
            }
        }
    }

    #[test]
    fn shape_tables_and_small_chunks_roundtrip_exact() {
        // Synthetic skewed image-like residual stream large enough to span multiple 16384-op chunks.
        let mut src = Vec::with_capacity(256 * 1024);
        let mut x = 0x1234_5678_9abc_def0u64;
        for i in 0..256 * 1024 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // Laplacian-like byte distribution with periodic row structure.
            let b = if (x & 7) == 0 {
                ((i / 64) ^ (x as usize & 31)) as u8
            } else {
                (x & 15) as u8
            };
            src.push(b);
        }

        let knobs = super::simd::Knobs {
            shape_tables: true,
            small_chunks: true,
            ..Default::default()
        };
        for level in [
            Level::SuperFastSimd,
            Level::FastestSimd,
            Level::SmallestSimd,
        ] {
            let mut enc = Vec::new();
            Encoder::new()
                .with_simd_knobs(knobs)
                .encode_block_tight(&mut enc, &src, level, || Ok(()))
                .unwrap();
            let mut dec = Vec::new();
            Decoder::new().decode(&mut dec, &enc).unwrap();
            assert_eq!(dec, src, "shaped+small_chunks roundtrip ({level:?})");

            // Tight chunk limit with small_chunks (16384 ops) must be <= 4 (1024 << 4 = 16384).
            let mut p = 1usize;
            while enc[p] & 0x80 != 0 {
                p += 1;
            }
            let k = enc[p + 1] & 7;
            assert!(
                k <= 4,
                "expected chunk_limit <= 4 with small_chunks, got {k}"
            );
        }

        // Verify literals_only + shape_tables and SmallestSimd + op_cost(2) + shape_tables.
        let lits_knobs = super::simd::Knobs {
            shape_tables: true,
            literals_only: true,
            ..Default::default()
        };
        let mut enc_lits = Vec::new();
        Encoder::new()
            .with_simd_knobs(lits_knobs)
            .encode_block_tight(&mut enc_lits, &src, Level::SuperFastSimd, || Ok(()))
            .unwrap();
        let mut dec_lits = Vec::new();
        Decoder::new().decode(&mut dec_lits, &enc_lits).unwrap();
        assert_eq!(dec_lits, src, "literals_only+shape roundtrip");

        let opt_knobs = super::simd::Knobs {
            shape_tables: true,
            op_cost: 3,
            ..Default::default()
        };
        let mut enc_opt = Vec::new();
        Encoder::new()
            .with_simd_knobs(opt_knobs)
            .encode_block_tight(&mut enc_opt, &src, Level::SmallestSimd, || Ok(()))
            .unwrap();
        let mut dec_opt = Vec::new();
        Decoder::new().decode(&mut dec_opt, &enc_opt).unwrap();
        assert_eq!(dec_opt, src, "SmallestSimd+op_cost(3)+shape roundtrip");

        let ultra_knobs = super::simd::Knobs {
            shape_tables: true,
            op_cost: 2,
            ..Default::default()
        };
        let mut enc_ultra = Vec::new();
        Encoder::new()
            .with_simd_knobs(ultra_knobs)
            .encode_block_tight(&mut enc_ultra, &src, Level::UltraSimd, || Ok(()))
            .unwrap();
        let mut dec_ultra = Vec::new();
        Decoder::new().decode(&mut dec_ultra, &enc_ultra).unwrap();
        assert_eq!(dec_ultra, src, "UltraSimd+op_cost(2)+shape roundtrip");
        assert!(
            enc_ultra.len() <= enc_opt.len(),
            "UltraSimd ({}) should be <= SmallestSimd ({})",
            enc_ultra.len(),
            enc_opt.len()
        );
    }
}
