use imij::Error;
use imij::planes::{Rect, SliceReader};
use imij::region::RegionReader;

// A 1×1 RGB8 pixel encoded with Fast-LZ in frozen v1 (`\x89IMI\r\n\x1a\n`, version 1).
// Keep this tiny witness in source so decoder-only tests need no encoder.
const V1: &[u8] = &[
    137, 73, 77, 73, 13, 10, 26, 10, 7, 1, 4, 128, 128, 32, 1, 1, 68, 65, 84, 65, 109, 12, 1, 64,
    0, 68, 1, 1, 0, 4, 1, 1, 16, 0, 2, 22, 21, 3, 2, 0, 0, 19, 0, 0, 0, 31, 3, 0, 0, 21, 71, 0, 0,
    0, 0, 0, 0, 0, 65, 17, 0, 140, 246, 82, 4, 200, 253, 126, 238, 133, 122, 72, 147, 235, 85, 32,
    98, 59, 29, 0, 12, 3, 0, 0, 0, 0, 0, 0, 5, 75, 223, 115, 17, 251, 138, 36, 219, 216, 25, 70,
    224, 194, 44, 4, 127, 63, 123, 252, 67, 19, 0, 50, 1, 112, 141, 175, 154, 155, 175, 30, 218,
    81, 40, 87, 110, 141, 84, 43, 218,
];

#[test]
fn only_wire_version_one_is_accepted() {
    assert_eq!(imij::header(V1).unwrap().version, 1);
    let (info, decoded) = imij::decode(V1).unwrap();
    assert_eq!(decoded, [42, 75, 190]);
    let stride = info.row_bytes();
    let mut cropped = vec![0; decoded.len()];
    RegionReader::open(SliceReader::new(V1))
        .unwrap()
        .decode_region(
            Rect::new(0, 0, info.width(), info.height()),
            &mut cropped,
            stride,
        )
        .unwrap();
    assert_eq!(cropped, decoded);
    let mut stream = imij::StreamDecoder::new(V1).unwrap();
    let mut row = vec![0; stride];
    assert!(stream.next_row(&mut row).unwrap());
    assert_eq!(row, decoded);
    assert!(!stream.next_row(&mut row).unwrap());

    // Every other header version byte must be rejected as Unsupported.
    for version in [0u8, 2, 3, 4, 5, 255] {
        let mut bad = V1.to_vec();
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

    // Legacy pre-freeze `IMIJ\r\n\x87\n` signatures (any version byte) must fail closed as NotImij.
    for version in [1u8, 4] {
        let mut legacy = V1.to_vec();
        legacy[..8].copy_from_slice(b"IMIJ\r\n\x87\n");
        legacy[9] = version;
        assert!(
            matches!(
                imij::header(&legacy).map_err(|err| err.decompose().0),
                Err(Error::NotImij)
            ),
            "legacy signature version {version}"
        );
        assert!(
            matches!(
                imij::decode(&legacy).map_err(|err| err.decompose().0),
                Err(Error::NotImij)
            ),
            "legacy decode version {version}"
        );
    }
}
