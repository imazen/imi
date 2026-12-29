use super::*;
use crate::{Channels, SampleType};

#[test]
fn transfer_table_is_shared_and_smallest_layout_cannot_evade_its_budget() {
    let cfg = LossyConfig::new(80.0).with_color(crate::LossyColor::Xyb);
    let mut full = ImageInfo::new(1, 1, Channels::Rgba, SampleType::U8);
    full.cicp = crate::Cicp::BT2100_PQ;
    let alpha_only = full.clone().with_significant_bits(&[8, 8, 8, 1]).unwrap();
    let color = full.clone().with_significant_bits(&[7, 8, 8, 8]).unwrap();
    let table = crate::lossy::decoder_transfer_table_bytes(&color, cfg.color);
    assert!(table > 0);
    for threads in [1, 4] {
        let baseline = lossy_bytes(&full, &cfg, threads);
        assert_eq!(lossy_bytes(&alpha_only, &cfg, threads), baseline);
        assert_eq!(lossy_bytes(&color, &cfg, threads), baseline);
    }
    let baseline = cfg.estimated_decoder_memory(&full).unwrap();
    let qybr_cfg = cfg.clone().with_color(crate::LossyColor::QYbr);
    let qybr_baseline = qybr_cfg.estimated_decoder_memory(&full).unwrap();
    assert_eq!(baseline, qybr_baseline + table as u64);
    let limited = cfg
        .clone()
        .with_decoder_memory_limit(DecoderMemoryLimit::new(qybr_baseline));
    assert!(plan_lossy(&full, &limited).is_err());
    let limited = cfg
        .clone()
        .with_decoder_memory_limit(DecoderMemoryLimit::new(baseline));
    assert_eq!(plan_lossy(&color, &limited).unwrap().1, baseline);
    // Table-backed transfers (PQ, HLG) charge the shared transfer table for
    // XYB; table-free transfers (sRGB SrgbPower, Linear, and QYbr) charge 0 B.
    for cicp in [crate::Cicp::BT2100_PQ, crate::Cicp::BT2100_HLG] {
        let mut info = ImageInfo::new(1, 1, Channels::Rgb, SampleType::U16);
        info.cicp = cicp;
        assert_eq!(
            lossy_bytes(&info, &cfg, 1) - lossy_bytes(&info, &qybr_cfg, 1),
            table
        );
    }
    let srgb_u16 = ImageInfo::new(1, 1, Channels::Rgb, SampleType::U16);
    assert_eq!(
        crate::lossy::decoder_transfer_table_bytes(&srgb_u16, cfg.color),
        0
    );
    let srgb_custom = ImageInfo::new(1, 1, Channels::Rgba, SampleType::U8)
        .with_significant_bits(&[7, 8, 8, 8])
        .unwrap();
    assert_eq!(
        crate::lossy::decoder_transfer_table_bytes(&srgb_custom, cfg.color),
        0
    );
    let mut u16_lin = ImageInfo::new(1, 1, Channels::Rgb, SampleType::U16);
    u16_lin.cicp.transfer_characteristics = 8;
    assert_eq!(
        crate::lossy::decoder_transfer_table_bytes(&u16_lin, cfg.color),
        0
    );
}

#[test]
fn reduces_stripes_then_groups_and_accounts_for_threads() {
    let info = ImageInfo::new(8193, 1025, Channels::Rgba, SampleType::U16);
    let mut short = LossyConfig::new(20.0);
    short.column_groups = Some(0);
    let bytes = short.estimated_decoder_memory(&info).unwrap();
    let cfg = short
        .with_stripe_block_rows(8)
        .with_decoder_memory_limit(DecoderMemoryLimit::new(bytes));
    let (plan, used) = plan_lossy(&info, &cfg).unwrap();
    assert_eq!(plan.stripe_block_rows, 1);
    assert_eq!(plan.column_groups, Some(0));
    assert!(used <= bytes);
    // More target threads consume more scratch regardless of the encoding host.
    let cfg = cfg.with_decoder_memory_limit(DecoderMemoryLimit::new(bytes).with_threads(4));
    let (plan, used) = plan_lossy(&info, &cfg).unwrap();
    assert!(plan.column_groups.is_some_and(|g| g > 0 && g < info.width));
    assert!(used <= bytes);
}

#[test]
fn restores_lanes_before_disabling_palette() {
    let info = ImageInfo::new(2049, 257, Channels::Rgba, SampleType::U8);
    let ordinary = EncodeConfig::default();
    let bytes = ordinary.estimated_decoder_memory(&info).unwrap();
    let cfg = EncodeConfig {
        lanes: Some(1),
        ..ordinary
    }
    .with_decoder_memory_limit(DecoderMemoryLimit::new(bytes));
    let (plan, used) = plan_lossless(&info, &cfg).unwrap();
    assert_eq!(plan.lanes, Some(16));
    assert!(plan.palette);
    assert!(used <= bytes);
}

#[test]
fn can_disable_palette_but_cannot_remove_the_streaming_row_floor() {
    let info = ImageInfo::new(2049, 257, Channels::Rgba, SampleType::U8);
    let without = EncodeConfig {
        palette: false,
        ..Default::default()
    };
    let bytes = without.estimated_decoder_memory(&info).unwrap();
    let cfg = EncodeConfig::default().with_decoder_memory_limit(DecoderMemoryLimit::new(bytes));
    let (plan, _) = plan_lossless(&info, &cfg).unwrap();
    assert!(!plan.palette);
    let cfg = cfg.with_decoder_memory_limit(DecoderMemoryLimit::new(1024));
    assert!(plan_lossless(&info, &cfg).is_err());
}

#[test]
fn arithmetic_and_impossible_limits_do_not_wrap_or_allocate() {
    let info = ImageInfo::new(u32::MAX, u32::MAX, Channels::Rgba, SampleType::F32);
    let cfg = EncodeConfig {
        stripe_rows: Some(1),
        column_groups: Some(1),
        ..Default::default()
    };
    assert_eq!(cfg.estimated_decoder_memory(&info), Err(Error::TooLarge));
    assert!(
        cfg.with_decoder_memory_limit(DecoderMemoryLimit::new(1))
            .estimated_decoder_memory(&info)
            .is_err()
    );
    assert!(
        LossyConfig::default()
            .with_decoder_memory_limit(DecoderMemoryLimit::new(1))
            .estimated_decoder_memory(&info)
            .is_err()
    );
}

// Re-encode only the nested DC lossless image of a real lossy payload
// (encoded with full restart states, so AC records are stored as-is, and
// without the unit table hint, so no span list needs rewriting). The
// AC/alpha records and outer quantization/color settings remain unchanged;
// the new DC head carries explicit tables, so the seed byte loses its DC
// scope. Walks the payload by SPEC 2.8/2.7.

#[test]
fn roomy_plans_preserve_requested_geometry_and_serialized_bytes() {
    let info = ImageInfo::new(65, 25, Channels::Rgba, SampleType::U16);
    let pixels: alloc::vec::Vec<u8> = (0..65 * 25 * 4)
        .flat_map(|i| ((i * 997) as u16).to_ne_bytes())
        .collect();
    let cfg = EncodeConfig {
        stripe_rows: Some(3),
        column_groups: Some(7),
        lanes: Some(1),
        ..Default::default()
    };
    let estimate = cfg.estimated_decoder_memory(&info).unwrap();
    let budgeted = cfg
        .clone()
        .with_decoder_memory_limit(DecoderMemoryLimit::new(estimate));
    let (plan, used) = plan_lossless(&info, &budgeted).unwrap();
    assert_eq!(used, estimate);
    assert_eq!(plan.column_groups, cfg.column_groups);
    assert_eq!(plan.stripe_rows, cfg.stripe_rows);
    assert_eq!(plan.lanes, cfg.lanes);
    assert_eq!(plan.palette, cfg.palette);
    let original = crate::encode(
        &pixels,
        info.row_bytes(),
        &info,
        &crate::Metadata::default(),
        &cfg,
    )
    .unwrap();
    let limited = crate::encode(
        &pixels,
        info.row_bytes(),
        &info,
        &crate::Metadata::default(),
        &budgeted,
    )
    .unwrap();
    assert_eq!(original, limited);
    let cfg = LossyConfig {
        column_groups: Some(8),
        stripe_block_rows: 3,
        ..LossyConfig::new(55.0)
    };
    let estimate = cfg.estimated_decoder_memory(&info).unwrap();
    let budgeted = cfg
        .clone()
        .with_decoder_memory_limit(DecoderMemoryLimit::new(estimate));
    let (plan, used) = plan_lossy(&info, &budgeted).unwrap();
    assert_eq!(used, estimate);
    assert_eq!(plan.column_groups, cfg.column_groups);
    assert_eq!(plan.stripe_block_rows, cfg.stripe_block_rows);
    let original = crate::encode_lossy(
        &pixels,
        info.row_bytes(),
        &info,
        &crate::Metadata::default(),
        &cfg,
    )
    .unwrap();
    let limited = crate::encode_lossy(
        &pixels,
        info.row_bytes(),
        &info,
        &crate::Metadata::default(),
        &budgeted,
    )
    .unwrap();
    assert_eq!(original, limited);
}
