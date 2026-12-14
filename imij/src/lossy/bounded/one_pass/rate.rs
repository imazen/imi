//! Existing-syntax AQ trials. All records of a source band are staged before
//! publication; global heads and the reserved final tail charge the file cap.
use super::*;
use crate::parse::records::{R_ALPHA, R_DC};
use crate::stream_encode::GroupRect;
use crate::v4::ObjectIntegrity;

const V4_TRAILER: u64 = ObjectIntegrity::ObjectsAndTiles.trailer_len() as u64;
const V4_KIND_DC: u64 = 51;
const V4_KIND_ALPHA: u64 = 53;
const V4_KIND_AC: u64 = 55;

fn v4_object_len(kind: u64, body_len: u64) -> Result<u64, Error> {
    let payload_len = body_len.checked_add(V4_TRAILER).ok_or(Error::TooLarge)?;
    (crate::varint_len(kind) as u64)
        .checked_add(crate::varint_len(payload_len) as u64)
        .and_then(|n| n.checked_add(payload_len))
        .ok_or(Error::TooLarge)
}

#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub frame_bytes: u64,
    pub band_record_bytes: u64,
}

impl Limits {
    pub(in crate::lossy::bounded) fn tail(self, p: &Plan, cfg: &LossyConfig) -> Result<u64, Error> {
        // Conservative upper bound for everything emitted after pass2 finishes:
        // final TILE_END (<= 64B), trailing uIDX (tag + len + count + entries +
        // 20B footer), and optional cSUM chunk.
        let band_cap = self.band_record_bytes.min(self.frame_bytes);
        let stripes = p.g.stripes() as u64;
        let units = (p.ng as u64).checked_mul(stripes).ok_or(Error::TooLarge)?;
        let unit_entry_max =
            2u64 + crate::varint_len(units) as u64 + crate::varint_len(band_cap) as u64;
        let tile_entry_max = 4u64 + crate::varint_len(stripes) as u64;
        let unit_entries = (p.record_count(false) as u64)
            .checked_mul(unit_entry_max)
            .ok_or(Error::TooLarge)?;
        let tile_entries = stripes
            .checked_mul(2)
            .and_then(|n| n.checked_mul(tile_entry_max))
            .ok_or(Error::TooLarge)?;
        let hashes = if cfg.checksum {
            self.frame_bytes
                .div_ceil(1 << STREAM_PIECE_LOG2)
                .checked_mul(cfg.hash.width() as u64)
                .ok_or(Error::TooLarge)?
        } else {
            0
        };
        unit_entries
            .checked_add(tile_entries)
            .and_then(|n| n.checked_add(hashes))
            .and_then(|n| n.checked_add(200))
            .ok_or(Error::TooLarge)
    }
}

pub(crate) fn admit(
    info: &ImageInfo,
    meta: &Metadata,
    cfg: &LossyConfig,
    max_index_bytes: u64,
    max_working_bytes: u64,
    limits: Limits,
) -> Result<(), Error> {
    if limits.frame_bytes == 0 || limits.band_record_bytes == 0 {
        return Err(Error::InvalidInput("rate budgets must be positive"));
    }
    // The common admission checks row and record geometry in u128 before
    // plan() uses usize products. Preserve that ordering on 32-bit targets.
    super::admit(info, meta, cfg, max_index_bytes, max_working_bytes)?;
    let p = configure(prepare_plan(info, cfg)?.plan, cfg)?;
    if !matches!(info.sample, SampleType::U8 | SampleType::U16) {
        return Err(Error::Unsupported(
            "budgeted one-pass requires U8/U16 input",
        ));
    }
    if cfg.local_ans_contexts || cfg.model_references {
        return Err(Error::Unsupported(
            "budgeted one-pass excludes local ANS contexts and model references",
        ));
    }
    if limits.tail(&p, cfg)? >= limits.frame_bytes {
        return Err(Error::TooLarge);
    }
    // Trial coefficients/units and staged DC/AC records coexist with the
    // source band and alpha. This is allocation admission, not an RSS claim.
    let blocks = p.work as u128 * p.g.bw as u128;
    let extra = blocks * (3 * NCH as u128 * (64 * 4 + 8) + 64)
        + p.work as u128 * 8 * p.g.w as u128 * p.bps as u128;
    let remaining = max_working_bytes
        .checked_sub(u64::try_from(extra).map_err(|_| Error::TooLarge)?)
        .ok_or(Error::TooLarge)?;
    super::admit(info, meta, cfg, max_index_bytes, remaining)
}

fn preview(
    session: &GroupEncodeSession,
    rect: GroupRect,
    bytes: &[u8],
    stride: usize,
) -> Result<Vec<u8>, Error> {
    let (encoded, start) = session.preview_group(rect, bytes, stride)?;
    let framed = &encoded[start..];
    let mut r = ByteReader::new(framed);
    if r.varint()? != crate::v1::R_STRIPE {
        return Err(Error::Corrupt("rate trial nested record"));
    }
    let n = usize::try_from(r.varint()?).map_err(|_| Error::TooLarge)?;
    if framed.len() - r.pos != n {
        return Err(Error::Corrupt("rate trial nested length"));
    }
    Ok(framed[r.pos..].to_vec())
}

fn ac_record(
    ac: &Ac,
    rl: Option<&EncodeTables<'_>>,
    huffman: Option<&huf::Encoder<'_>>,
    u: &StripeCoefs,
) -> Vec<u8> {
    let mut out = Vec::new();
    match ac {
        Ac::Rl(_) => {
            let mut lanes: [Vec<Sym>; NL] = core::array::from_fn(|_| Vec::new());
            stripe_symbols(u, u.bw, &mut lanes);
            encode_lanes_tables(rl.unwrap(), &lanes, u.bw.min(NL), &mut out);
        }
        Ac::Huf(t) => {
            let encoder = huffman.unwrap();
            let (counts, widths) = stripe_counts_widths(u, u.bw);
            let symbols = huf::stripe_syms(&counts, &widths, u.nby * u.bw);
            let (magnitudes, signs) = stripe_raw_split(u, u.bw, &counts, &widths);
            for (symbols, map) in [
                (&symbols.luma, &t.luma_map[..]),
                (&symbols.chroma, &t.chroma_map[..]),
                (&symbols.wid, &t.wid_map[..]),
            ] {
                let mut section = Vec::new();
                encoder.encode_section(symbols, map, &mut section);
                put_varint(&mut out, section.len() as u64);
                out.extend_from_slice(&section);
            }
            put_varint(&mut out, magnitudes.len() as u64);
            out.extend_from_slice(&magnitudes);
            out.extend_from_slice(&signs);
        }
    }
    out
}

pub(in crate::lossy::bounded) async fn pass2<X: StreamIo>(
    p: &Plan,
    cfg: &LossyConfig,
    prep: &mut Prepared,
    io: &mut Drive<'_, X>,
    limits: Limits,
) -> Result<(), Error> {
    let reserve = limits.tail(p, cfg)?;
    let rl = match &prep.ac {
        Ac::Rl(t) => Some(EncodeTables::new(&t.freq, &t.ctx_map)),
        _ => None,
    };
    let huffman = match &prep.ac {
        Ac::Huf(t) => Some(t.encoder()),
        _ => None,
    };
    let mut band = Vec::new();
    let mut alpha_plane = Vec::new();
    let columns = if p.gcols == 0 { p.g.bw } else { p.gcols / 8 };
    for (by0, by1) in p.bands() {
        let y0 = if let Some(first) = prep.first_band.take() {
            band = first;
            0
        } else {
            io.rows(2, by0, by1, &mut band).await?
        };
        let available = limits
            .frame_bytes
            .checked_sub(reserve)
            .and_then(|n| n.checked_sub(io.end))
            .ok_or(Error::TooLarge)?
            .div_ceil(p.g.bh.saturating_sub(by0).div_ceil(p.work) as u64)
            .min(limits.band_record_bytes);
        let stripe = by0 / p.sb as usize;
        // Alpha never depends on the AQ trial. Stage it once; a failed
        // encode is terminal, so no advanced alpha state escapes a refusal.
        let mut alpha = Vec::new();
        if let Some((session, _)) = &mut prep.alpha {
            let rows = p.alpha_plane(&band, y0, stripe, &mut alpha_plane);
            for _ in 0..p.ng {
                let rect = session
                    .next_group()
                    .ok_or(Error::Corrupt("rate alpha order"))?;
                if rect.y as usize != y0 || rect.height as usize != rows {
                    return Err(Error::Corrupt("rate alpha geometry"));
                }
                session.push_group(&alpha_plane[rect.x as usize * p.bps..], p.g.w * p.bps)?;
                alpha.push(take_stripe_record(session)?);
            }
        }
        let alpha_bytes = alpha.iter().enumerate().try_fold(0u64, |n, (gi, a)| {
            let group_id = (stripe * p.ng + gi) as u64;
            let body_len = (crate::varint_len(group_id) as u64)
                .checked_add(1)
                .and_then(|v| v.checked_add(a.len() as u64))
                .ok_or(Error::TooLarge)?;
            n.checked_add(v4_object_len(V4_KIND_ALPHA, body_len)?)
                .ok_or(Error::TooLarge)
        })?;
        let rl_compact = u64::from(matches!(prep.ac, Ac::Rl(_)));
        let tile_id = stripe as u64;
        let is_non_final_tile = stripe + 1 < p.g.stripes();
        let tile_begin_len = v4_object_len(
            crate::registry::TILE_BEGIN,
            crate::varint_len(tile_id) as u64,
        )?;
        let tile_children = (p.ng as u64) * if p.alpha.is_some() { 3 } else { 2 };
        let mut chosen = None;
        // The first fitting tested scale wins. Entropy sizes need not be
        // monotonic; failure means none of these candidates fit, not that
        // every encoder permitted by the format must fail.
        for code in [64u8, 80, 96, 128, 160, 192, 224, 255] {
            io.stop().check().map_err(|_| Error::Cancelled)?;
            let sc = p.stripe_with_aq(&band, y0, stripe, Some(code));
            let mut dc = Vec::new();
            dc_band(
                p,
                core::slice::from_ref(&sc),
                by0,
                by1,
                false,
                true,
                &mut dc,
            );
            let stride = p.g.bw * 16;
            let mut dc_records = Vec::new();
            let mut ac_records = Vec::new();
            let mut units = Vec::new();
            let mut unit_bytes = alpha_bytes;
            for (gi, u) in p.units(sc).into_iter().enumerate() {
                let x = gi * columns;
                let group_id = (stripe * p.ng + gi) as u64;
                let gid_len = crate::varint_len(group_id) as u64;
                let rect = GroupRect {
                    x: x as u32,
                    y: by0 as u32,
                    width: columns.min(p.g.bw - x) as u32,
                    height: (by1 - by0) as u32,
                };
                let d = preview(&prep.dc_session, rect, &dc[x * 16..], stride)?;
                let a = ac_record(&prep.ac, rl.as_ref(), huffman.as_ref(), &u);
                let settings = super::super::v4::convert::encoder_settings_with_bypass(
                    &u, &p.layouts, false, false, false,
                )?;
                let dc_body = gid_len
                    .checked_add(1)
                    .and_then(|v| v.checked_add(d.len() as u64))
                    .ok_or(Error::TooLarge)?;
                let ac_body = gid_len
                    .checked_add(crate::varint_len(settings.len() as u64) as u64)
                    .and_then(|v| v.checked_add(settings.len() as u64))
                    .and_then(|v| v.checked_add(1 + rl_compact))
                    .and_then(|v| v.checked_add(a.len() as u64))
                    .ok_or(Error::TooLarge)?;
                unit_bytes = unit_bytes
                    .checked_add(v4_object_len(V4_KIND_DC, dc_body)?)
                    .and_then(|n| n.checked_add(v4_object_len(V4_KIND_AC, ac_body).ok()?))
                    .ok_or(Error::TooLarge)?;
                dc_records.push(d);
                ac_records.push(a);
                units.push(u);
            }
            let bytes = if is_non_final_tile {
                let tile_bytes_before_end = tile_begin_len
                    .checked_add(unit_bytes)
                    .ok_or(Error::TooLarge)?;
                let end_body = (crate::varint_len(tile_id) as u64)
                    .checked_add(crate::varint_len(tile_bytes_before_end) as u64)
                    .and_then(|v| v.checked_add(crate::varint_len(tile_children) as u64))
                    .and_then(|v| v.checked_add(V4_TRAILER))
                    .ok_or(Error::TooLarge)?;
                let end_len = v4_object_len(crate::registry::TILE_END, end_body)?;
                let next_begin_len = v4_object_len(
                    crate::registry::TILE_BEGIN,
                    crate::varint_len(tile_id + 1) as u64,
                )?;
                unit_bytes
                    .checked_add(end_len)
                    .and_then(|n| n.checked_add(next_begin_len))
                    .ok_or(Error::TooLarge)?
            } else {
                unit_bytes
            };
            if bytes <= available {
                chosen = Some((dc, dc_records, ac_records, units, bytes));
                break;
            }
        }
        let (dc, expected_dc, ac, units, bytes) = chosen.ok_or(Error::TooLarge)?;
        let mut actual_dc = Vec::new();
        for expected in expected_dc {
            let rect = prep
                .dc_session
                .next_group()
                .ok_or(Error::Corrupt("rate DC order"))?;
            prep.dc_session
                .push_group(&dc[rect.x as usize * 16..], p.g.bw * 16)?;
            let actual = take_stripe_record(&mut prep.dc_session)?;
            if actual != expected {
                return Err(Error::Corrupt("rate trial changed DC payload"));
            }
            actual_dc.push(actual);
        }
        let before = io.end;
        for (gi, ((dc, ac), u)) in actual_dc.into_iter().zip(ac).zip(units).enumerate() {
            io.emit(R_DC, &dc).await?;
            if let Some(alpha) = alpha.get(gi) {
                io.emit(R_ALPHA, alpha).await?;
            }
            io.emit_ac(&ac, &u).await?;
        }
        if io.end - before != bytes {
            return Err(Error::Corrupt("rate band byte accounting"));
        }
    }
    if !prep.dc_session.is_finished() || prep.alpha.as_ref().is_some_and(|(s, _)| !s.is_finished())
    {
        return Err(Error::Corrupt("rate nested image incomplete"));
    }
    Ok(())
}
