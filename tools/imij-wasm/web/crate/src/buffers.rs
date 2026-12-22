//! Browser-owned allocations obey the decoder's default output limits before
//! allocation, including padded canvases and the concatenated frame result.
use imij::Error;
#[cfg(any(
    feature = "full",
    feature = "polyfill",
    feature = "animations",
    feature = "threads",
    test
))]
use imij::{ImageInfo, Limits};

#[cfg(any(
    feature = "full",
    feature = "polyfill",
    feature = "animations",
    feature = "threads",
    test
))]
pub(super) fn layout(info: &ImageInfo, padding: usize) -> Result<(usize, usize), Error> {
    let pixels = u64::from(info.width()) * u64::from(info.height());
    let row = (info.width() as usize)
        .checked_mul(info.bytes_per_pixel())
        .ok_or(Error::TooLarge)?;
    let stride = row.checked_add(padding).ok_or(Error::TooLarge)?;
    let size = stride
        .checked_mul(info.height() as usize)
        .ok_or(Error::TooLarge)?;
    if pixels > Limits::DEFAULT.max_pixels || size as u64 > Limits::DEFAULT.max_bytes {
        return Err(Error::TooLarge);
    }
    Ok((stride, size))
}

#[cfg_attr(not(feature = "full"), allow(dead_code))]
pub(super) fn filled(size: usize, value: u8) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    out.try_reserve_exact(size).map_err(|_| Error::TooLarge)?;
    out.resize(size, value);
    Ok(out)
}

#[cfg(any(feature = "full", feature = "animations", test))]
pub(super) fn reserve_result(out: &mut Vec<u8>, additional: usize) -> Result<(), Error> {
    let size = out.len().checked_add(additional).ok_or(Error::TooLarge)?;
    if size as u64 > Limits::DEFAULT.max_bytes {
        return Err(Error::TooLarge);
    }
    out.try_reserve(additional).map_err(|_| Error::TooLarge)
}

#[cfg(any(feature = "full", feature = "animations", test))]
pub(super) fn try_push_bounded<T>(
    out: &mut Vec<T>,
    value: T,
    max_items: usize,
) -> Result<(), Error> {
    if out.len() >= max_items {
        return Err(Error::TooLarge);
    }
    out.try_reserve(1).map_err(|_| Error::TooLarge)?;
    out.push(value);
    Ok(())
}

/// Expand `width` RGB8 pixels stored in `row[..width * 3]` into opaque RGBA8
/// pixels in `row[..width * 4]` in place, walking backwards so unread source
/// bytes are never overwritten.
#[cfg(any(feature = "full", feature = "polyfill", test))]
pub(super) fn expand_rgb8_row_to_rgba8_in_place(row: &mut [u8], width: usize) {
    let row = &mut row[..width * 4];
    let mut px = width;
    while px >= 4 {
        px -= 4;
        let s = px * 3;
        let d = px * 4;
        let src: [u8; 12] = row[s..s + 12].try_into().unwrap();
        let dst = [
            src[0], src[1], src[2], 255, src[3], src[4], src[5], 255, src[6], src[7], src[8], 255,
            src[9], src[10], src[11], 255,
        ];
        row[d..d + 16].copy_from_slice(&dst);
    }
    while px > 0 {
        px -= 1;
        let s = px * 3;
        let d = px * 4;
        let r = row[s];
        let g = row[s + 1];
        let b = row[s + 2];
        row[d] = r;
        row[d + 1] = g;
        row[d + 2] = b;
        row[d + 3] = 255;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use imij::{Channels, SampleType};

    #[test]
    fn in_place_rgb_to_rgba_matches_packed_reference() {
        for width in [0usize, 1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65] {
            let rgb: Vec<u8> = (0..width * 3)
                .map(|i| ((i * 37 + 13) & 255) as u8)
                .collect();
            let mut expected = vec![0u8; width * 4];
            if width > 0 {
                garb::bytes::rgb_to_rgba(&rgb, &mut expected).unwrap();
            }
            let mut buf = vec![0xA5u8; width * 4];
            buf[..rgb.len()].copy_from_slice(&rgb);
            expand_rgb8_row_to_rgba8_in_place(&mut buf, width);
            assert_eq!(buf, expected, "width={width}");
        }
    }

    #[test]
    fn bounds_precede_allocation_and_include_padding() {
        let image = ImageInfo::new(17, 3, Channels::Rgb, SampleType::U16);
        assert_eq!(layout(&image, 13), Ok((115, 345)));
        assert_eq!(layout(&image, usize::MAX), Err(Error::TooLarge));
        let large = ImageInfo::new(120_000_001, 1, Channels::Gray, SampleType::U8);
        assert_eq!(layout(&large, 0), Err(Error::TooLarge));
        let bytes = ImageInfo::new(120_000_000, 1, Channels::Rgba, SampleType::U64);
        assert_eq!(layout(&bytes, 0), Err(Error::TooLarge));
        let mut result = vec![1, 2, 3];
        assert_eq!(
            reserve_result(&mut result, Limits::DEFAULT.max_bytes as usize),
            Err(Error::TooLarge)
        );
        assert_eq!(result, [1, 2, 3]);
        assert_eq!(
            reserve_result(&mut result, usize::MAX),
            Err(Error::TooLarge)
        );
        let mut items = Vec::new();
        assert_eq!(try_push_bounded(&mut items, 1u32, 2), Ok(()));
        assert_eq!(try_push_bounded(&mut items, 2u32, 2), Ok(()));
        assert_eq!(try_push_bounded(&mut items, 3u32, 2), Err(Error::TooLarge));
        assert_eq!(items, [1, 2]);
    }
}
