// `minlz_differential` target: one raw MinLZ v1.1 block through
// - the vendored pure-safe decoder under every archmage token permutation
//   (AVX-512 / AVX2 / scalar exec and PivCo tiers on x86-64, NEON / scalar
//   on aarch64), and
// - MinIO's `minio-minlz` decoder (the upstream implementation the vendored
//   one is wire-exact with) plus, for SIMD blocks, its clean-room
//   `minlz::reference` decoder.
//
// All must agree on success and, when successful, on every byte. Zero
// tolerance. Fuzz-only (the oracles contain unsafe code and are never imij
// dependencies); the stable replay runs the imij-only half (all tiers) via
// `minlz_block_core.rs`.

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

use crate::block::{MAX_OUT, decode_once};

/// Upstream decoder outcome for `data` (`None` above [`MAX_OUT`]).
pub fn upstream(data: &[u8]) -> Option<Result<Vec<u8>, ()>> {
    match minlz::decoded_len(data) {
        Ok(n) if n > MAX_OUT => return None,
        _ => {}
    }
    let mut v = Vec::new();
    Some(minlz::decode(&mut v, data).map(|()| v).map_err(|_| ()))
}

/// Whether `data` has a SIMD block header (magic, then a varint `>= 1 << 24`).
fn is_simd(data: &[u8]) -> bool {
    if data.len() < 2 || data[0] != 0 {
        return false;
    }
    let mut v = 0u64;
    for (i, &b) in data[1..].iter().take(10).enumerate() {
        v |= u64::from(b & 0x7f) << (7 * i);
        if b < 0x80 {
            return v >= 1 << 24;
        }
    }
    false
}

/// Every vendored tier's outcome must equal `expect`.
pub fn check_tiers(data: &[u8], expect: &Option<Result<Vec<u8>, ()>>) {
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        let got = decode_once(data);
        let tier = imij::__fuzz::minlz::active_tier();
        assert!(
            &got == expect,
            "vendored MinLZ tier {tier} ({perm}) differs: got {:?}, expected {:?}",
            got.as_ref().map(|r| r.as_ref().map(Vec::len)),
            expect.as_ref().map(|r| r.as_ref().map(Vec::len)),
        );
    });
    assert!(report.permutations_run >= 1);
}

pub fn run(data: &[u8]) {
    let ours = decode_once(data);
    let theirs = upstream(data);
    match (&ours, &theirs) {
        (None, _) | (_, None) => {
            // Over the size cap: both must at least agree it is large.
            assert!(
                ours.is_none() && theirs.is_none(),
                "decoded_len disagrees around the size cap"
            );
            return;
        }
        (Some(a), Some(b)) => match (a, b) {
            (Ok(x), Ok(y)) => assert!(x == y, "vendored and upstream bytes differ"),
            (Err(()), Err(())) => {}
            (Ok(_), Err(())) => panic!("vendored accepted a block upstream refuses"),
            (Err(()), Ok(_)) => panic!("vendored refused a block upstream accepts"),
        },
    }
    if is_simd(data) {
        let reference = minlz::reference::decode_simd_block(data).map_err(|_| ());
        let ours = ours.as_ref().unwrap();
        match (ours, &reference) {
            (Ok(x), Ok(y)) => assert!(x == y, "vendored and reference bytes differ"),
            (Err(()), Err(())) => {}
            (Ok(_), Err(())) => panic!("vendored accepted a SIMD block the reference refuses"),
            (Err(()), Ok(_)) => panic!("vendored refused a SIMD block the reference accepts"),
        }
    }
    check_tiers(data, &ours);
}
