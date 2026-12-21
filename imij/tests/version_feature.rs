use imij::Error;
use imij::planes::{Rect, SliceReader};
use imij::region::RegionReader;

// A 1×1 RGB8 pixel encoded with Quick in V4.
// Keep this tiny witness in source so decoder-only tests need no encoder.
const V4: &[u8] = &[
    73, 77, 73, 74, 13, 10, 135, 10, 7, 4, 4, 128, 128, 1, 1, 1, 68, 65, 84, 65, 101, 12, 1, 64, 0,
    8, 1, 1, 0, 4, 1, 1, 16, 0, 2, 22, 21, 3, 2, 0, 0, 19, 0, 0, 0, 23, 3, 0, 0, 21, 63, 0, 0, 0,
    0, 0, 0, 0, 65, 17, 0, 165, 53, 16, 104, 74, 134, 228, 219, 187, 73, 2, 41, 87, 207, 73, 224,
    59, 21, 0, 0, 42, 75, 190, 163, 62, 63, 174, 161, 108, 202, 99, 8, 27, 120, 217, 55, 159, 254,
    40, 67, 19, 0, 42, 1, 84, 16, 48, 219, 65, 194, 134, 60, 153, 44, 79, 206, 44, 166, 227, 83,
];

#[test]
fn only_wire_version_four_is_accepted() {
    assert_eq!(imij::header(V4).unwrap().version, 4);
    let (info, decoded) = imij::decode(V4).unwrap();
    assert_eq!(decoded, [42, 75, 190]);
    let stride = info.row_bytes();
    let mut cropped = vec![0; decoded.len()];
    RegionReader::open(SliceReader::new(V4))
        .unwrap()
        .decode_region(
            Rect::new(0, 0, info.width(), info.height()),
            &mut cropped,
            stride,
        )
        .unwrap();
    assert_eq!(cropped, decoded);
    let mut stream = imij::StreamDecoder::new(V4).unwrap();
    let mut row = vec![0; stride];
    assert!(stream.next_row(&mut row).unwrap());
    assert_eq!(row, decoded);
    assert!(!stream.next_row(&mut row).unwrap());

    // Every other header version byte must be rejected as Unsupported.
    for version in [0u8, 1, 2, 3, 5, 255] {
        let mut bad = V4.to_vec();
        bad[9] = version;
        assert!(
            matches!(
                imij::header(&bad).map_err(|err| err.decompose().0),
                Err(Error::Unsupported(_))
            ),
            "header version {version}"
        );
        assert!(
            matches!(
                imij::decode(&bad).map_err(|err| err.decompose().0),
                Err(Error::Unsupported(_))
            ),
            "decode version {version}"
        );
        assert!(
            matches!(
                RegionReader::open(SliceReader::new(bad.as_slice())),
                Err(Error::Unsupported(_))
            ),
            "region version {version}"
        );
        assert!(
            matches!(
                imij::StreamDecoder::new(&bad).map_err(|err| err.decompose().0),
                Err(Error::Unsupported(_))
            ),
            "stream version {version}"
        );
        assert!(
            matches!(imij::FrameDecoder::new(&bad), Err(Error::Unsupported(_))),
            "frames version {version}"
        );
    }
}
