use super::*;

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// Index planes of `n` entries: flat regions with edges, noise, rows that
/// repeat the row above, a blank start, dithering, and uniform noise (escape
/// heavy).
fn plane(kind: usize, gw: usize, rows: usize, n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    let mut v = vec![0u8; gw * rows];
    for y in 0..rows {
        for x in 0..gw {
            let r = rng(&mut s);
            let c = match kind {
                0 => (x / 5 + y / 3) % n,
                1 if r.is_multiple_of(9) => (r >> 8) as usize % n,
                1 => (x / 7 + 2 * (y / 4)) % n,
                2 => ((x * x + y * 3) / 11) % n,
                3 if y < rows / 3 => 0,
                3 => ((x ^ y) / 2) % n,
                4 => ((x + y) % 2 + 2 * ((x / 9) % 2)) % n,
                _ => (r >> 8) as usize % n,
            };
            v[y * gw + x] = c as u8;
        }
        // Repeated rows (typical rows after the first).
        if kind != 5 && y > 0 && rng(&mut s).is_multiple_of(3) {
            v.copy_within((y - 1) * gw..y * gw, y * gw);
        }
    }
    v
}

/// SPEC 2.14 pixel by pixel: one unit's indices from the bytes after its
/// entries.
fn reference(
    t: &Table,
    has_bitmap: bool,
    bytes: &[u8],
    rows: usize,
    gw: usize,
    lw: usize,
    n: usize,
) -> Vec<u8> {
    let widths = crate::v1::lane_widths(gw, lw);
    let (typical, rest) = if has_bitmap {
        split_rows(bytes, rows).unwrap()
    } else {
        (vec![false; rows], bytes)
    };
    let (words, x0) = if typical.iter().all(|&t| t) {
        assert!(rest.is_empty(), "all-typical stripe must have empty stream");
        (Words::EMPTY, [RANS_L; NL])
    } else {
        Words::from_bytes(rest, crate::v1::active_lanes(&widths)).unwrap()
    };
    let mut x = x0;
    let mut wp = 0;
    let mut v = vec![0u8; rows * gw];
    let at = |v: &[u8], y: isize, c: isize| -> u32 {
        if y < 0 || c < 0 || c as usize >= gw {
            0
        } else {
            v[y as usize * gw + c as usize] as u32
        }
    };
    // One binary symbol of lane `l`: 1 when the slot is at least `p`.
    let bin = |x: &mut u32, wp: &mut usize, p: u32| -> bool {
        let slot = *x % M;
        let bit = slot >= p;
        let (f, b) = if bit { (M - p, slot - p) } else { (p, slot) };
        *x = f * (*x / M) + b;
        if *x < RANS_L {
            *x = (*x << 16) | words.word(*wp) as u32;
            *wp += 1;
        }
        bit
    };
    for r in 0..rows {
        if typical[r] {
            for c in 0..gw {
                v[r * gw + c] = at(&v, r as isize - 1, c as isize) as u8;
            }
            continue;
        }
        for s in 0..lw {
            let lanes: Vec<usize> = (0..NL).filter(|&l| s < widths[l] as usize).collect();
            let tmpl: Vec<[u32; 10]> = lanes
                .iter()
                .map(|&l| {
                    let c = (l * lw + s) as isize;
                    core::array::from_fn(|k| {
                        let (dy, dx) = T10[k];
                        let (mut y, cc) = (r as isize + dy, c + dx);
                        if dy == 0 && cc < (l * lw) as isize {
                            y -= 1;
                        }
                        at(&v, y, cc)
                    })
                })
                .collect();
            let mut val: Vec<Option<u32>> = vec![None; lanes.len()];
            for (i, &l) in lanes.iter().enumerate() {
                let t9 = &tmpl[i];
                let w = t9[9];
                let mut ctx = ((w == 0) as usize) << 9;
                for k in 0..9 {
                    ctx |= ((t9[k] == w) as usize) << k;
                }
                if !bin(&mut x[l], &mut wp, t.a[ctx]) {
                    val[i] = Some(w);
                } else if n <= 2 {
                    val[i] = Some(1 - w);
                }
            }
            for j in 0..5 {
                for (i, &l) in lanes.iter().enumerate() {
                    if val[i].is_some() {
                        continue;
                    }
                    let t9 = &tmpl[i];
                    let c = t9[CAND[j]];
                    if c == t9[9] || CAND[..j].iter().any(|&q| t9[q] == c) {
                        continue;
                    }
                    let cnt = t9.iter().filter(|&&e| e == c).count().min(7);
                    if !bin(&mut x[l], &mut wp, t.b[8 * j + cnt]) {
                        val[i] = Some(c);
                    }
                }
            }
            for (i, &l) in lanes.iter().enumerate() {
                if val[i].is_none() {
                    let e = t.dec[(x[l] % M) as usize];
                    x[l] = ((e >> 8) & 0x7FF) * (x[l] / M) + (e >> 19);
                    if x[l] < RANS_L {
                        x[l] = (x[l] << 16) | words.word(wp) as u32;
                        wp += 1;
                    }
                    val[i] = Some(e & 0xFF);
                }
            }
            for (i, &l) in lanes.iter().enumerate() {
                v[r * gw + l * lw + s] = val[i].unwrap() as u8;
            }
        }
    }
    assert_eq!(wp, words.len, "every word read");
    v
}

/// One unit through a kernel tier, rows emitted as bytes.
#[allow(clippy::too_many_arguments)]
fn kernel_decode(
    rowf: kernel::RowFn,
    t: &Table,
    has_bitmap: bool,
    bytes: &[u8],
    rows: usize,
    gw: usize,
    lw: usize,
    n: usize,
) -> Vec<u8> {
    let widths = crate::v1::lane_widths(gw, lw);
    let (typical, rest) = if has_bitmap {
        split_rows(bytes, rows).unwrap()
    } else {
        (vec![false; rows], bytes)
    };
    let (words, x) = if typical.iter().all(|&t| t) {
        assert!(rest.is_empty(), "all-typical stripe must have empty stream");
        (Words::EMPTY, [RANS_L; NL])
    } else {
        Words::from_bytes(rest, crate::v1::active_lanes(&widths)).unwrap()
    };
    let mut st = LaneState {
        x,
        run: [0; NL],
        wp: 0,
    };
    let mut rw = Rows::new(lw, gw, n, typical);
    rw.tbl = (0..=255u8).collect();
    let mut out = vec![0u8; rows * gw];
    for r in 0..rows {
        rw.decode_with(
            rowf,
            t,
            &words,
            &mut st,
            &widths,
            lw,
            &mut out[r * gw..(r + 1) * gw],
        );
    }
    assert_eq!(st.wp, words.len, "every word read");
    out
}

/// Units of every entry count and lane geometry: the encoder's planes come
/// back from the SPEC reference and from every kernel tier.
#[test]
fn tiers_and_reference_reconstruct_the_encoder_planes() {
    // Token permutations are process-wide. Keep tiers stable from detection through use.
    let _tokens = archmage::testing::lock_token_testing();
    let mut checked = 0;
    for n in [1usize, 2, 3, 4, 5, 9, 17, 64, 256] {
        for &(gw, rows) in &[
            (1usize, 1usize),
            (2, 3),
            (3, 7),
            (16, 5),
            (17, 9),
            (31, 4),
            (40, 33),
            (65, 20),
            (233, 21),
        ] {
            // Full lanes, and narrow lanes that leave some empty.
            for lw in [gw.div_ceil(NL), gw.div_ceil(4).max(1)] {
                let planes: Vec<Vec<u8>> = (0..6)
                    .map(|k| {
                        plane(
                            k,
                            gw,
                            rows,
                            n,
                            (n * 7919 + gw * 13 + rows) as u64 + k as u64,
                        )
                    })
                    .collect();
                // Entry counts as the planes use them (at most n).
                let units: Vec<UnitIndices<'_>> = planes
                    .iter()
                    .enumerate()
                    .map(|(k, p)| UnitIndices {
                        unit: (0, rows, 0, gw, lw),
                        idx: p,
                        n: *p.iter().max().unwrap() as usize + 1,
                        shared: (k & 1) == 0,
                    })
                    .collect();
                let (rec, streams) = encode(&units, None, 1);
                let t = Table::read(&rec, &[8]).unwrap();
                for (u, (has_bm, st)) in units.iter().zip(&streams) {
                    let want = u.idx;
                    let got = reference(&t, *has_bm, st, rows, gw, lw, u.n);
                    assert_eq!(got, want, "reference n={n} {gw}x{rows} lw={lw}");
                    for (name, f) in kernel::tiers() {
                        let got = kernel_decode(f, &t, *has_bm, st, rows, gw, lw, u.n);
                        assert_eq!(got, want, "{name} n={n} {gw}x{rows} lw={lw}");
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked >= 9 * 9 * 2 * 6);
}

/// Parallel and serial encoding produce the same bytes.
#[test]
fn encoding_is_deterministic_across_threads() {
    let planes: Vec<Vec<u8>> = (0..6).map(|k| plane(k, 70, 30, 12, 5 + k as u64)).collect();
    let units: Vec<UnitIndices<'_>> = planes
        .iter()
        .map(|p| UnitIndices {
            unit: (0, 30, 0, 70, 5),
            idx: p,
            n: 12,
            shared: false,
        })
        .collect();
    assert_eq!(encode(&units, None, 1), encode(&units, None, 4));
}

/// Record 35: exact length, probabilities at most M, and the escape table.
#[test]
fn record_admission() {
    let p = plane(1, 40, 20, 9, 3);
    let units = [UnitIndices {
        unit: (0, 20, 0, 40, 3),
        idx: &p,
        n: 9,
        shared: false,
    }];
    let (rec, _) = encode(&units, None, 1);
    assert!(Table::read(&rec, &[8]).is_ok());
    let mut long = rec.clone();
    long.push(0);
    assert!(matches!(Table::read(&long, &[8]), Err(Error::Corrupt(_))));
    assert!(matches!(
        Table::read(&rec[..rec.len() - 1], &[8]),
        Err(Error::Corrupt(_))
    ));
    // The first context's probability set to M + 1 (11 bits).
    let mut w = BitWriter::new();
    w.put(7, 3);
    w.put(0, 1); // binary_only = 0
    w.put(1, 1);
    w.put(M + 1, 11);
    for _ in 1..1024 + NBCTX {
        w.put(0, 1);
    }
    w.put(0, 2);
    assert!(matches!(
        Table::read(&w.finish(), &[8]),
        Err(Error::Corrupt(_))
    ));
    // No escape table: every slot decodes 0 and keeps the state.
    let mut w = BitWriter::new();
    w.put(0, 3);
    w.put(0, 1); // binary_only = 0
    for _ in 0..1024 + NBCTX + 2 {
        w.put(0, 1);
    }
    let t = Table::read(&w.finish(), &[8]).unwrap();
    for slot in [0, 1, 511, 1023] {
        let e = t.dec[slot];
        let x = 5 * M + slot as u32;
        assert_eq!(
            (e & 0xFF, ((e >> 8) & 0x7FF) * (x >> LOG_M) + (e >> 19)),
            (0, x)
        );
    }
    // Precision below 11 bits scales the value; shared entries take each
    // slot's depth.
    let mut w = BitWriter::new();
    w.put(2, 3);
    w.put(0, 1); // binary_only = 0
    w.put(1, 1);
    w.put(37, 6);
    for _ in 1..1024 + NBCTX + 1 {
        w.put(0, 1);
    }
    w.put(1, 1);
    w.put(1, 8);
    for v in [5u32, 300, 7, 1023] {
        w.put(v, if v > 255 || v == 1023 { 10 } else { 3 });
    }
    let t = Table::read(&w.finish(), &[3, 10]).unwrap();
    assert_eq!(t.a[0], 37 << 4);
    assert_eq!(t.shared, Some(vec![vec![5, 7], vec![300, 1023]]));
    // binary_only = 1 omits candidate & escape tables and rejects > 2 shared entries.
    let mut w = BitWriter::new();
    w.put(2, 3);
    w.put(1, 1); // binary_only = 1
    for _ in 0..1024 {
        w.put(0, 1);
    }
    w.put(1, 1); // shared present
    w.put(1, 8); // 2 entries
    w.put(1, 1);
    w.put(0, 1);
    let t_bin = Table::read(&w.finish(), &[1]).unwrap();
    assert!(t_bin.binary_only);
    assert_eq!(t_bin.shared, Some(vec![vec![1, 0]]));
    let mut w_bad = BitWriter::new();
    w_bad.put(2, 3);
    w_bad.put(1, 1);
    for _ in 0..1024 {
        w_bad.put(0, 1);
    }
    w_bad.put(1, 1);
    w_bad.put(2, 8); // 3 entries -> corrupt on binary_only!
    w_bad.put(0, 8);
    w_bad.put(1, 8);
    w_bad.put(2, 8);
    assert!(matches!(
        Table::read(&w_bad.finish(), &[8]),
        Err(Error::Corrupt(_))
    ));
}

/// The typical-row bitmap's padding bits must be 0.
#[test]
fn typical_row_padding() {
    assert!(split_rows(&[0b0000_0101], 3).is_ok());
    assert!(split_rows(&[0b0000_1101], 3).is_err());
    assert!(split_rows(&[0xFF], 8).is_ok());
    assert!(split_rows(&[], 1).is_err());
    // Nine rows take two bytes: rows 1 and 8 repeat the row above.
    let (t, rest) = split_rows(&[0b10, 1, 2], 9).unwrap();
    assert_eq!(t.iter().filter(|&&b| b).count(), 2);
    assert!(t[1] && t[8]);
    assert_eq!(rest, &[2]);
    assert!(split_rows(&[0b10, 0b11], 9).is_err());
}

#[test]
fn select_shared_palette_covers_subset_over_256_total_colors() {
    // 6 units sharing 40 colors + 2 disjoint units with 180 unique colors each
    // (> 256 total colors across the image, so global palette is impossible).
    let shared_colors: Vec<u64> = (0..40u64).map(|i| (i << 32) | (i << 16) | i).collect();
    let mut pals: Vec<Option<(Option<Vec<u64>>, Vec<u8>, usize)>> = Vec::new();
    for u in 0..6usize {
        let entries = shared_colors.clone();
        let idx: Vec<u8> = (0..256).map(|i| ((i + u) % 40) as u8).collect();
        pals.push(Some((Some(entries), idx, 40)));
    }
    for u in 0..2usize {
        let base = 1000 + (u as u64) * 300;
        let entries: Vec<u64> = (0..180u64)
            .map(|i| ((base + i) << 16) | (i & 0xFF))
            .collect();
        let idx: Vec<u8> = (0..256).map(|i| (i % 180) as u8).collect();
        pals.push(Some((Some(entries), idx, 180)));
    }
    let before: Vec<Vec<u64>> = pals
        .iter()
        .map(|p| {
            let (own, idx, _) = p.as_ref().unwrap();
            let e = own.as_ref().unwrap();
            idx.iter().map(|&i| e[i as usize]).collect()
        })
        .collect();

    let shared = select_shared_palette(&mut pals, 3).expect("shared subset should save headers");
    assert_eq!(shared.len(), 40);
    // First 6 units should share the palette; last 2 keep their own.
    for p in &pals[..6] {
        assert!(p.as_ref().unwrap().0.is_none());
    }
    for p in &pals[6..] {
        assert!(p.as_ref().unwrap().0.is_some());
    }
    // Every pixel color must be preserved identically after remapping.
    for (u, p) in pals.iter().enumerate() {
        let (own, idx, _) = p.as_ref().unwrap();
        let table = own.as_deref().unwrap_or(&shared);
        let after: Vec<u64> = idx.iter().map(|&i| table[i as usize]).collect();
        assert_eq!(after, before[u], "unit {u} pixels changed");
    }
}

#[test]
fn reorder_by_escapes_keeps_index_zero_and_preserves_pixels() {
    // Entry 0 is background, entry 1 is a single big block (few escapes),
    // entries 2..12 appear in scattered noisy speckles (many escapes).
    let (gw, rows) = (64usize, 16usize);
    let mut entries: Vec<u64> = (0..12u64).map(|i| i * 0x01_0001_0001).collect();
    let mut idx = vec![0u8; gw * rows];
    // Big solid block of index 1 (very few escapes, high pixel count).
    for y in 0..8 {
        for x in 0..32 {
            idx[y * gw + x] = 1;
        }
    }
    // Scattered transitions into index 11 (highest escape count, lower pixel count).
    let mut s = 0x1234_5678u64;
    for y in 8..16 {
        for x in 0..gw {
            let r = rng(&mut s);
            idx[y * gw + x] = if r.is_multiple_of(5) {
                11
            } else if r.is_multiple_of(13) {
                (r % 10) as u8 + 2
            } else {
                0
            };
        }
    }
    let before: Vec<u64> = idx.iter().map(|&i| entries[i as usize]).collect();
    let orig_bg = entries[0];
    let orig_noisy = entries[11];

    let mut pals = vec![Some((Some(entries), idx, 12))];
    reorder_by_escapes(&mut pals, None, |_| (0, rows, 0, gw, gw.div_ceil(NL)), 1);

    let (own, new_idx, _) = pals[0].as_ref().unwrap();
    entries = own.clone().unwrap();
    assert_eq!(entries[0], orig_bg, "background entry 0 must stay fixed");
    assert_eq!(
        entries[1], orig_noisy,
        "most-escaped entry should move to index 1"
    );
    let after: Vec<u64> = new_idx.iter().map(|&i| entries[i as usize]).collect();
    assert_eq!(after, before);
}

#[test]
fn adaptive_geometry_and_shared_lut_cache_roundtrip() {
    use crate::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};

    // Build a 160x128 RGB image where each 16-row band uses 140 distinct colors
    // (disjoint across bands so every 64-row stripe has >256 colors, while every
    // 16-row stripe has <=140 colors and alternating bands share a 140-color set).
    let (w, h) = (160u32, 128u32);
    let info = ImageInfo::new(w, h, Channels::Rgb, SampleType::U8);
    let rb = info.row_bytes();
    let mut px = vec![0u8; rb * h as usize];
    for y in 0..h as usize {
        let band = y / 16;
        let palette_group = band % 2; // 2 shared groups of 140 colors = 280 total (>256)
        for x in 0..w as usize {
            let ci = if (x / 4 + y) % 5 == 0 {
                (x * 7 + y * 13) % 140
            } else {
                0
            };
            let off = (y * w as usize + x) * 3;
            px[off] = (palette_group * 120 + (ci % 120)) as u8;
            px[off + 1] = ((ci * 3 + palette_group * 70) & 0xFF) as u8;
            px[off + 2] = ((ci * 5 + palette_group * 40) & 0xFF) as u8;
        }
    }
    let meta = Metadata::default();
    let auto_enc = ImiEncoderConfig::lossless()
        .with_effort(7.5)
        .encode_samples_raw(ImageRef::new(&px, rb, &info), &meta)
        .unwrap();
    let fixed_enc = ImiEncoderConfig::lossless()
        .with_effort(7.5)
        .tune_lossless(|t| t.stripe_rows = Some(64))
        .encode_samples_raw(ImageRef::new(&px, rb, &info), &meta)
        .unwrap();

    // Verify 0-bit exact decode at 1 thread and 4 threads for both.
    for enc in [&auto_enc, &fixed_enc] {
        for threads in [1, 4] {
            let mut out = vec![0u8; px.len()];
            crate::v1::decode_into_threads(enc, &mut out, rb, threads).unwrap();
            assert_eq!(out, px, "exact lossless mismatch at {threads}t");
        }
    }
    assert!(
        auto_enc.len() <= fixed_enc.len(),
        "auto geometry ({}) should not regress vs fixed hs=64 ({})",
        auto_enc.len(),
        fixed_enc.len()
    );

    // Also test a distinct second global-palette image decoded sequentially to
    // exercise `StripeCore`'s `TMPL_SHARED` LUT cache invalidation.
    let mut px2 = vec![0u8; rb * h as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let ci = (x / 3 + y / 2) % 32;
            let off = (y * w as usize + x) * 3;
            px2[off] = (200 - ci * 5) as u8;
            px2[off + 1] = (ci * 7) as u8;
            px2[off + 2] = (50 + ci * 4) as u8;
        }
    }
    let enc2 = ImiEncoderConfig::lossless()
        .with_effort(7.5)
        .encode_samples_raw(ImageRef::new(&px2, rb, &info), &meta)
        .unwrap();
    let (_, dec2) = crate::v1::decode(&enc2).unwrap();
    assert_eq!(dec2, px2);
}
