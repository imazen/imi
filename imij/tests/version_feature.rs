use imij::Error;
use imij::planes::{Rect, SliceReader};
use imij::region::RegionReader;

// A 1×1 RGB8 pixel encoded with Fast-LZ in V4.
// Keep this tiny witness in source so decoder-only tests need no encoder.
const V4: &[u8] = &[
    73, 77, 73, 74, 13, 10, 135, 10, 7, 4, 4, 128, 128, 32, 1, 1, 68, 65, 84, 65, 103, 12, 1, 64,
    0, 68, 1, 1, 0, 4, 1, 1, 16, 0, 2, 22, 21, 3, 2, 0, 0, 19, 0, 0, 0, 25, 3, 0, 0, 21, 65, 0, 0,
    0, 0, 0, 0, 0, 65, 17, 0, 18, 209, 202, 67, 162, 138, 109, 27, 245, 147, 42, 88, 210, 79, 229,
    247, 59, 23, 0, 11, 0, 0, 75, 223, 115, 237, 82, 181, 160, 104, 164, 82, 162, 83, 163, 246, 56,
    78, 101, 219, 245, 67, 19, 0, 44, 1, 197, 84, 250, 73, 180, 215, 137, 231, 187, 151, 213, 53,
    189, 181, 124, 60,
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
