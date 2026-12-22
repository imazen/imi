//! Exact-size comparison. Each row feeds identical filtered bytes to all three
//! compressors, then sends each complete packet through the production inverse.
use super::*;
use crate::v4::{
    MINLZ, MISA, ZSTD, inter_delta,
    minlz::encode::{Encoder, Level},
};
use how_far::NoPulse;

/// Group sizes in misa77, MinLZ, Zstd order. The optional second triple
/// leaves the palette outside the compressor for a matched placement control.
pub type FilterSizes = (u8, [usize; 3], Option<[usize; 3]>);

pub fn filter_matrix(
    width: usize,
    rows: usize,
    ch: Channels,
    st: SampleType,
    pixels: &[u8],
    reference: Option<&[u8]>,
) -> Vec<FilterSizes> {
    let bpp = ch.count() * st.bytes();
    assert!(group_fits(width, rows, bpp));
    let stride = width * bpp;
    assert_eq!(pixels.len(), stride * rows);
    assert!(reference.is_none_or(|r| r.len() == pixels.len()));
    let mut z = dict::GroupCompressor::new(3);
    let mut m = misa77::Compressor::new().with_mode(misa77::CompressionMode::EntropyOptimal);
    let mut l = Encoder::new();
    let mut zs = ZstdFilterScratch::default();
    let mut fs = FastLzScratch::default();
    let mut sizes = Vec::new();
    for spec in registry::FILTERS {
        if !spec.admits(ch, st) || spec.inter_only && reference.is_none() {
            continue;
        }
        let mut body = Vec::new();
        let id = spec.id;
        match id {
            FILTER_TEMP_SUB => inter_delta::forward_temp_sub(
                pixels,
                stride,
                reference.unwrap(),
                stride,
                width,
                rows,
                bpp,
                &mut body,
                &NoPulse,
            )
            .unwrap(),
            FILTER_TEMP_SUB_SG_PLANAR => inter_delta::forward_temp_sub_sg_planar(
                pixels,
                stride,
                reference.unwrap(),
                stride,
                width,
                rows,
                ch,
                &mut body,
                &NoPulse,
            )
            .unwrap(),
            FILTER_TEMP_SPAN8_UP | FILTER_TEMP_SPAN8_DELTA => {
                inter_delta::forward_temp_span8(
                    pixels,
                    stride,
                    reference.unwrap(),
                    stride,
                    width,
                    rows,
                    ch,
                    st,
                    id == FILTER_TEMP_SPAN8_DELTA,
                    &mut body,
                    &NoPulse,
                )
                .unwrap();
            }
            _ => match spec.forward(pixels, stride, width, rows, ch, st, &mut body, &NoPulse) {
                Ok(()) => {}
                Err(Error::InvalidInput(_)) if matches!(id, 17 | 20 | 21) => continue,
                Err(e) => panic!("filter {id}: {e:?}"),
            },
        }
        if body.len() > MAX_ZSTD_GROUP_RAW_BYTES {
            continue;
        }
        let mut measure = |skip: usize| {
            let raw = &body[skip..];
            if raw.is_empty() {
                return [1 + skip; 3];
            }
            let mut pkt = vec![crate::v4::group_header(MISA, id)];
            pkt.resize(1 + m.bound(raw.len()), 0);
            let n = m.compress(raw, &mut pkt[1..], misa77::Unstoppable).unwrap();
            pkt.truncate(1 + n);
            let mut min = vec![crate::v4::group_header(MINLZ, id)];
            l.encode_block_tight(&mut min, raw, Level::FastestSimd, || Ok(()))
                .unwrap();
            let mut zstd = vec![crate::v4::group_header(ZSTD, id)];
            z.compress_with_pulse(&mut zstd, raw, &how_far::NoPulse)
                .unwrap();
            [pkt, min, zstd].map(|bytes| {
                if skip == 0 {
                    let mut dst = reference.map_or_else(|| vec![0; pixels.len()], <[u8]>::to_vec);
                    if bytes[0] & 7 == ZSTD {
                        decode_filter_group(
                            (width, rows),
                            ch,
                            st,
                            &bytes,
                            &mut dst,
                            stride,
                            &mut zs,
                            None,
                            reference.is_some(),
                            &mut || Ok(()),
                        )
                        .unwrap();
                    } else {
                        fast_lz::decode_group(
                            (width, rows),
                            ch,
                            st,
                            &bytes,
                            &mut dst,
                            stride,
                            &mut fs,
                            reference.is_some(),
                            &mut || Ok(()),
                        )
                        .unwrap();
                    }
                    assert!(
                        dst == pixels,
                        "pixel mismatch for {ch:?} {st:?} header {}",
                        bytes[0]
                    );
                }
                bytes.len() + skip
            })
        };
        let inside = measure(0);
        let outside =
            matches!(id, 17 | 21).then(|| measure(1 + (body[0] as usize + 1) * ch.count()));
        sizes.push((id, inside, outside));
    }
    sizes
}
