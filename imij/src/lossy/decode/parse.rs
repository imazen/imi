//! Lossy stream header/table parsing, region geometry, and ROI decoding.

use super::recon::*;
use crate::lossy::*;

// ---- decoding ---------------------------------------------------------------

/// The partition map at the start of every lossy unit record.
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MapKind {
    /// No map (neither record 21 nor 23).
    None,
    /// Superblock merges (record 21, SPEC 2.9.2).
    Merges,
    /// Merges and 4x4 split flags (record 23, SPEC 2.11.2).
    Joint,
}

/// Decode tables of the rANS lanes.
pub(in crate::lossy) struct RansTables {
    pub(in crate::lossy) dec: alloc::boxed::Box<[u32; coef::MAX_TABLES << LOG_M]>,
    #[cfg_attr(
        not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "wasm32"
        )),
        allow(dead_code)
    )]
    pub(in crate::lossy) cmap: alloc::boxed::Box<[u8; coef::NRAW_PAD]>,
    /// `cmap` widened to u32 (hardware-gather table).
    #[cfg(target_arch = "x86_64")]
    pub(in crate::lossy) cmap32: alloc::boxed::Box<[u32; coef::NRAW_PAD]>,
}

impl RansTables {
    pub(in crate::lossy) fn new(tables: &Tables) -> Self {
        let cmap = tables.padded_map();
        Self {
            dec: tables.dec_tables(),
            #[cfg(target_arch = "x86_64")]
            cmap32: cmap
                .iter()
                .map(|&v| u32::from(v))
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            cmap,
        }
    }
}

/// Planning allowances live beside the structures/constants they account for.
pub(crate) fn decoder_table_bytes() -> u128 {
    // Fixed 64-bit-sized allowance keeps encoder plans identical on wasm32.
    const HEADER_ALLOWANCE: usize = 16 * 1024;
    let rans = core::mem::size_of::<[u32; coef::MAX_TABLES << LOG_M]>() + coef::NRAW_PAD * 5;
    let huffman = (huf::MAX_CNT_TABLES + huf::MAX_WID_TABLES) * (1 << huf::LOG) * 2;
    let models = coef::MAX_TABLES * (2 * coef::ALPHA * 4 + 64) + 2 * coef::NRAW_PAD;
    (rans.max(huffman) + models + 2 * HEADER_ALLOWANCE + 32 * 1024) as u128
}

pub(crate) fn decoder_recon_bytes() -> u128 {
    // Vec growth, plane padding, linear color row and run descriptors. The
    // public decoder uses RECON_CHUNK; lab-only overrides are outside the plan.
    (2 * ((RECON_CHUNK * 8 + 16) * 8 * NCH * 4 + RECON_CHUNK * 8 * 3 * 4)) as u128
}
