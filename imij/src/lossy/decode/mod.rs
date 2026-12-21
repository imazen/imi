//! Lossy decoder: bitstream parsing, ROI decoding, stripe coefficient decoding,
//! and color reconstruction.

pub(super) mod parse;
pub(super) mod recon;

#[cfg(feature = "encode")]
pub(crate) use parse::MapKind;
pub(crate) use parse::{decoder_recon_bytes, decoder_table_bytes};
#[cfg(feature = "lab")]
pub(crate) use recon::IDCT_FMA;
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
pub(crate) use recon::aq_dequant_in;
pub(in crate::lossy) use recon::expand_rgb8_to_rgba8_in_place;
#[cfg(all(target_arch = "x86_64", any(test, feature = "lab")))]
pub(crate) use recon::force_gather;
#[cfg(all(target_arch = "x86_64", feature = "lab"))]
pub(crate) use recon::kernel_choice_str;
#[cfg(all(test, feature = "encode", feature = "lab", feature = "std"))]
pub(crate) use recon::scoped_recon_chunk_override;
#[cfg(all(feature = "std", feature = "lab"))]
pub(crate) use recon::set_keep_scratch;
pub(crate) use recon::{aq_dequant, decoder_transfer_table_bytes, prof};
#[cfg(any(all(test, feature = "encode"), feature = "lab"))]
pub(crate) use recon::{set_dc_split, set_pairs, set_recon_chunk};
#[allow(unused_imports)]
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use recon::{split_group, split_unpack_bc};
