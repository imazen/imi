#![forbid(unsafe_code)]
#![cfg(feature = "encode")]

use imij::{Channels, ImageInfo, ImageRef, ImiEncoderConfig, Metadata, SampleType};

#[test]
fn north_context_rans_scalar_and_simd_agree() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    let cfg = ImiEncoderConfig::lossless()
        .with_threads(1)
        .tune_lossless(|t| t.rans_nctx = true);
    let build = |pixels: &[u8], info: &ImageInfo| {
        cfg.encode_samples(ImageRef::packed(pixels, info), &Metadata::default())
            .unwrap()
    };
    let cases: Vec<_> = [Channels::Gray, Channels::Rgb, Channels::Rgba]
        .into_iter()
        .flat_map(|channels| {
            [SampleType::U8, SampleType::U16, SampleType::F16]
                .into_iter()
                .flat_map(move |sample| {
                    [(1, 1), (67, 9), (305, 131)]
                        .map(|(width, rows)| (width, rows, channels, sample))
                })
        })
        .map(|(width, rows, channels, sample)| {
            let info = ImageInfo::new(width, rows, channels, sample);
            let stride = width as usize * info.bytes_per_pixel();
            let pixels: Vec<u8> = (0..stride * rows as usize)
                .map(|i| {
                    let x = i % stride;
                    let y = i / stride;
                    (x.wrapping_mul(y + 13) ^ (x >> (y % 9)) ^ (y * 7)) as u8
                })
                .collect();
            let file = build(&pixels, &info);
            (info, stride, pixels, file)
        })
        .collect();

    let _report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        for (info, stride, pixels, file) in &cases {
            assert_eq!(&build(pixels, info), file, "wire: {info:?}, {perm:?}");
            let mut decoded = vec![0; pixels.len()];
            for threads in [1, 8] {
                imij::decode_into_threads(file, &mut decoded, *stride, threads).unwrap();
                assert_eq!(&decoded, pixels, "pixels: {info:?}, {perm:?}, {threads}t");
            }
        }
    });
}
