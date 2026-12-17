//! Evaluate exact storage coding on an identical, checked physical quantization.
use how_far::NoPulse;
use imij::science::{RasterF32Reader, RasterF32Source, ScienceRecords};
use imij::{DecodeSpeed, ImiEncoderConfig, Limits};
use std::{fs, hint::black_box, path::Path, sync::Arc, time::Duration};
use xxhash_rust::xxh3::xxh3_128;

fn bench_config(group: &mut zenbench::BenchGroup, cells: usize) {
    let config = group.config();
    config
        .min_rounds(24)
        .max_rounds(24)
        .auto_rounds(false)
        .warmup_time(Duration::from_millis(90))
        .max_wall_time(Duration::from_secs(150));
    config.min_iterations = 1;
    config.max_iterations = 1;
    group.throughput(zenbench::Throughput::Elements(cells as u64));
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(
        args.len(),
        9,
        "INPUT WIDTH HEIGHT CENTER_CROP UNIT BOUND OUTPUT_DIR sizes|timing"
    );
    let (width, height) = (
        args[2].parse::<u32>().unwrap(),
        args[3].parse::<u32>().unwrap(),
    );
    let crop = args[4].parse::<u32>().unwrap();
    assert!(crop <= width.min(height));
    let unit = &args[5];
    let bound = args[6].parse::<f64>().unwrap();
    let output = Path::new(&args[7]);
    let timing = match args[8].as_str() {
        "sizes" => false,
        "timing" => true,
        _ => panic!("expected sizes or timing"),
    };
    let bytes = fs::read(&args[1]).unwrap();
    println!("input	xxh3-128:{:032x}", xxh3_128(&bytes));
    assert_eq!(bytes.len(), width as usize * height as usize * 4);
    let (x, y, w, h) = if crop == 0 {
        (0, 0, width, height)
    } else {
        ((width - crop) / 2, (height - crop) / 2, crop, crop)
    };
    let values = bytes
        .chunks_exact(width as usize * 4)
        .skip(y as usize)
        .take(h as usize)
        .flat_map(|row| row[x as usize * 4..(x + w) as usize * 4].chunks_exact(4))
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    let valid: Vec<_> = values.iter().map(|x| !x.is_nan()).collect();
    let cells = values.len();
    let source = RasterF32Source::new(w, h, &values, unit)
        .unwrap()
        .with_validity(&valid)
        .unwrap();
    let config = ImiEncoderConfig::lossless()
        .with_effort(2.0)
        .with_threads(1);
    let tiers = [
        ("balanced", DecodeSpeed::Balanced),
        ("compact", DecodeSpeed::Compact),
        ("fast", DecodeSpeed::Fast),
        ("fastest", DecodeSpeed::Fastest),
    ];
    fs::create_dir_all(output).unwrap();

    let exact = source.encode(&config, &NoPulse).unwrap();
    let mut native_control: Option<Vec<u8>> = None;
    let mut files = Vec::new();
    for (name, tier) in tiers {
        let bytes = source
            .with_max_error(bound)
            .unwrap()
            .encode(&config.clone().with_decode_speed(tier), &NoPulse)
            .unwrap();
        let (info, stored) = imij::decode(&bytes).unwrap();
        let (probe, metadata) = imij::probe(&bytes).unwrap();
        assert_eq!(info, probe);
        if let Some(ref earlier) = native_control {
            assert_eq!(earlier, &stored);
        }
        let width = info.sample().bytes();
        let records = ScienceRecords::from_metadata(&info, &metadata).unwrap();
        let calibration = &records.calibration[0];
        let mut reader = RasterF32Reader::open(&bytes, Limits::DEFAULT, &NoPulse).unwrap();
        let decoded = reader.read_all(1, &NoPulse).unwrap();
        let mut max_code = 0_u32;
        let mut worst_error = 0.0_f64;
        for (i, code_bytes) in stored.chunks_exact(width).enumerate() {
            let code = match info.sample() {
                imij::SampleType::U16 => {
                    u32::from(u16::from_ne_bytes(code_bytes.try_into().unwrap()))
                }
                imij::SampleType::U32 => u32::from_ne_bytes(code_bytes.try_into().unwrap()),
                _ => panic!("expected an integer grid"),
            };
            assert_eq!(code != 0, valid[i]);
            max_code = max_code.max(code);
            let output = decoded.values()[i];
            if valid[i] {
                let expected = (f64::from(code) * calibration.slope + calibration.offset) as f32;
                assert_eq!(output.to_bits(), expected.to_bits());
                worst_error = worst_error.max((f64::from(output) - f64::from(values[i])).abs());
            } else {
                assert_eq!(output.to_bits(), 0x7fc0_0000);
            }
        }
        assert!(worst_error <= bound);
        for threads in [2, 4, 8] {
            let other = reader.read_all(threads, &NoPulse).unwrap();
            assert!(
                decoded
                    .values()
                    .iter()
                    .zip(other.values())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        let packed = (cells * (u32::BITS - max_code.leading_zeros()) as usize).div_ceil(8);
        println!(
            "{name}\t{cells}\t{bound}\t{worst_error:.12}\t{}\t{}\t{packed}\t{}\t{}",
            exact.len(),
            stored.len(),
            bytes.len(),
            info.sample().bytes()
        );
        fs::write(output.join(format!("{name}.imi")), &bytes).unwrap();
        native_control = Some(stored);
        files.push((name, Arc::<[u8]>::from(bytes), info));
    }
    println!("exact	xxh3-128:{:032x}", xxh3_128(&exact));
    for (name, bytes, _) in &files {
        println!("identity	{name}	xxh3-128:{:032x}", xxh3_128(bytes));
    }
    fs::write(output.join("exact.imi"), exact).unwrap();
    fs::write(output.join("grid.native"), native_control.unwrap()).unwrap();

    if !timing {
        return;
    }
    let report = zenbench::run(|suite| {
        suite.plan().workload_id = Some(output.file_name().unwrap().to_string_lossy().into());
        suite.group("decode-native", |group| {
            bench_config(group, cells);
            for (name, bytes, info) in &files {
                let stride = info.row_bytes();
                for threads in [1, 2, 4, 8] {
                    let mut dst = vec![0; stride * h as usize];
                    let bytes = Arc::clone(bytes);
                    group.bench(format!("{name}-{threads}t"), move |b| {
                        b.iter(|| {
                            imij::decode_into_threads(&bytes, &mut dst, stride, threads).unwrap();
                            black_box(&dst);
                        })
                    });
                }
            }
        });
        suite.group("decode-physical", |group| {
            bench_config(group, cells);
            for &(name, ref bytes, _) in [&files[0], &files[3]] {
                for threads in [1, 2, 4, 8] {
                    let bytes = Arc::clone(bytes);
                    group.bench(format!("{name}-{threads}t"), move |b| {
                        let mut reader =
                            RasterF32Reader::open(&bytes, Limits::DEFAULT, &NoPulse).unwrap();
                        b.iter(|| {
                            black_box(reader.read_all(threads, &NoPulse).unwrap());
                        })
                    });
                }
            }
        });
        suite.group("decode-native-aa", |group| {
            bench_config(group, cells);
            let (_, bytes, info) = &files[0];
            let stride = info.row_bytes();
            for label in ["a", "b"] {
                let mut dst = vec![0; stride * h as usize];
                let bytes = Arc::clone(bytes);
                group.bench(label, move |b| {
                    b.iter(|| {
                        imij::decode_into_threads(&bytes, &mut dst, stride, 1).unwrap();
                        black_box(&dst);
                    })
                });
            }
        });
    });
    report.save(&output.join("timing.json")).unwrap();
}
