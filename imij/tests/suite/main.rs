//! Consolidated integration test suite for `imij`.
//!
//! Grouping ordinary integration tests into a single binary avoids linking
//! 100+ redundant test executables while preserving every test module path
//! (`cargo test --profile fast-test -p imij --test suite -- <module>`).
#![forbid(unsafe_code)]

#[path = "../common/mod.rs"]
mod common;
#[path = "../science_util/mod.rs"]
mod science_util;

mod ac_scale;
#[cfg(feature = "lab")]
mod ac_table_stats;
mod adaptive_color;
mod alpha_modes;
mod baseline_types;
mod bilevel;
#[cfg(all(feature = "lab", feature = "std"))]
mod block_lab;
mod bounded_lossy;
mod bounded_lossy_passes;
#[cfg(all(feature = "std", feature = "encode"))]
mod bounded_lossy_plan_alloc;
mod bounded_lossy_session;
#[cfg(all(feature = "std", feature = "lab"))]
mod budgeted_one_pass;
mod checksum;
mod checksum_writers;
mod codec_animation;
mod codec_animation_encode;
mod codec_bounded;
mod codec_decode;
mod codec_encode;
mod codec_encode_memory;
mod codec_progress;
mod codec_row_decode;
mod codec_rows;
mod codec_stream_output;
mod color_metadata;
mod color_origin;
mod complex_planes;
mod container;
mod corrupt;
mod decode_progress;
#[cfg(feature = "std")]
mod decode_reader_session;
mod decode_resource_rows;
mod decode_resources;
mod decoder_memory;
#[cfg(feature = "lab")]
mod dering;
mod effort;
mod encoder_layout;
mod exact_blocks;
mod ext32;
mod float_quant;
mod frames;
#[cfg(feature = "extended")]
mod frames_inter_64;
mod frames_owned;
mod fuzz_regression;
#[cfg(feature = "std")]
mod group_append_rows;
#[cfg(feature = "std")]
mod group_checksum;
#[cfg(feature = "std")]
mod group_encode;
#[cfg(feature = "std")]
mod group_forward_bands;
#[cfg(feature = "std")]
mod group_forward_rows;
#[cfg(feature = "std")]
mod group_growing;
#[cfg(feature = "std")]
mod group_index;
mod group_session;
mod inter_maps;
#[cfg(feature = "lab")]
mod jpeg_coefficients;
#[cfg(all(feature = "lab", feature = "std"))]
mod lab_seed_bank;
#[cfg(feature = "extended")]
mod lossy_u32;
mod lz_corruption;
#[cfg(feature = "std")]
mod malformed;
mod mixed_pages;
mod model_grammar;
mod near_lossless;
mod parametric_cicp;
mod pixel_checksum;
mod pixel_models;
mod planar;
mod planes;
#[cfg(feature = "extended")]
mod planes_u32;
mod precision;
mod profiles;
mod pulse_one_shot;
mod quality_scale;
mod rans_run_min;
#[cfg(feature = "lab")]
mod rdoq;
mod reader;
#[cfg(feature = "std")]
mod readiness_20261005;
mod region;
mod region_observed;
mod run_cap;
mod samples;
mod samples_decorrelation;
mod science;
mod science_categories;
mod science_planes;
#[cfg(all(feature = "encode", feature = "extended"))]
mod science_v2_v3_security;
mod scientific_profile;
mod sequence_items;
mod significant_bits;
mod small_transforms;
#[cfg(feature = "std")]
mod subblocks;
mod superblocks;
#[cfg(feature = "lab")]
mod table_counts;
mod template;
mod tier1_lossless;
mod trellis;
#[cfg(feature = "lab")]
mod trellis_lab_switches;
mod v1_roundtrip;
mod v4_bounded_lossy;
mod v4_byte_filter_conformance;
mod v4_collections;
mod v4_encode_only;
mod v4_rans_nctx_dispatch;
#[cfg(all(feature = "encode", feature = "extended"))]
mod v4_science_integrity;
mod validation;
mod value_tables;
