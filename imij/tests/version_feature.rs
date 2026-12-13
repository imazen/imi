use imij::Error;
use imij::planes::{Rect, SliceReader};
use imij::region::RegionReader;

// A 1×1 RGB8 pixel encoded with Quick in V4.
// Keep this tiny witness in source so decoder-only tests need no encoder.
const V4: &[u8] = &[
    73, 77, 73, 74, 13, 10, 135, 10, 8, 4, 4, 128, 128, 128, 2, 1, 1, 68, 65, 84, 65, 97, 8, 1, 64,
    0, 1, 8, 1, 1, 0, 2, 22, 21, 3, 2, 0, 0, 19, 0, 0, 0, 23, 3, 0, 0, 21, 63, 0, 0, 0, 0, 0, 0, 0,
    65, 17, 0, 199, 165, 110, 142, 172, 221, 61, 28, 201, 151, 82, 67, 237, 5, 125, 47, 59, 21, 0,
    0, 42, 75, 190, 16, 126, 234, 57, 244, 198, 71, 243, 230, 148, 249, 242, 176, 2, 161, 8, 67,
    19, 0, 42, 1, 27, 243, 36, 90, 174, 216, 190, 197, 45, 204, 122, 56, 106, 77, 62, 55,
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
            Rect::new(0, 0, info.width, info.height),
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
        if cfg!(feature = "v3") && matches!(version, 2 | 3) {
            continue;
        }
        let mut bad = V4.to_vec();
        bad[9] = version;
        assert!(
            matches!(imij::header(&bad), Err(Error::Unsupported(_))),
            "header version {version}"
        );
        assert!(
            matches!(imij::decode(&bad), Err(Error::Unsupported(_))),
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
            matches!(imij::StreamDecoder::new(&bad), Err(Error::Unsupported(_))),
            "stream version {version}"
        );
        assert!(
            matches!(imij::FrameDecoder::new(&bad), Err(Error::Unsupported(_))),
            "frames version {version}"
        );
    }
}
