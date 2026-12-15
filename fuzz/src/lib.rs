pub mod archive_table_structured;
pub mod v4_container_parity;
pub mod v4_planar_color;

const FILE_CAP: usize = 1 << 20;
const PIXEL_CAP: u64 = 4096;

fn control(input: &[u8], i: usize) -> u8 {
    input.get(i).copied().unwrap_or(0)
}

fn samples(input: &[u8], len: usize, salt: u8) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let b = input.get(i % input.len().max(1)).copied().unwrap_or(0);
            b.wrapping_add((i as u8).wrapping_mul(29))
                .wrapping_add(salt)
        })
        .collect()
}

fn limits() -> imij::Limits {
    let mut limits = imij::Limits::DEFAULT;
    limits.max_pixels = PIXEL_CAP;
    limits.max_bytes = FILE_CAP as u64;
    limits
}

fn policy() -> imij::decode_resources::DecodePolicy {
    imij::decode_resources::DecodePolicy::default()
        .with_output_limits(limits())
        .with_max_input_bytes(FILE_CAP as u64)
        .with_max_metadata_bytes(1 << 16)
        .with_max_work_units(1 << 28)
        .with_max_working_bytes(32 << 20)
}

#[cfg(test)]
mod tests {
    #[test]
    fn container_routes() {
        for i in 0..=15 {
            super::v4_container_parity::check(&[i, i + 3, i * 7, i * 11, i * 13]);
        }
    }

    #[test]
    fn planar_routes() {
        for i in 0..=23 {
            super::v4_planar_color::check(&[i, i + 1, i + 3, i * 7, i * 11]);
        }
    }

    #[test]
    fn archive_table_routes() {
        for i in 0..=15 {
            super::archive_table_structured::check(&[i, i * 5, i * 7, i * 11]);
        }
    }
}
