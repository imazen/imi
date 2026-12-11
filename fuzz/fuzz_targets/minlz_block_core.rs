// `minlz_block` target: arbitrary bytes as one raw MinLZ v1.1 block through
// the vendored pure-safe decoder (`imij::__fuzz::minlz`).
//
// Contracts checked (zero tolerance):
// - no panic, hang or allocation beyond the decoded size plus fixed scratch;
// - `decode_into` writes nothing past the length it reports (a sentinel tail
//   follows the output) and refuses a buffer one byte short;
// - `decoded_len`, `decode` (allocating, reusing a dirty `Vec`) and
//   `decode_into` agree on success/failure and on the bytes;
// - a decoder reused after this input (successful or not) decodes it again
//   identically (no state leaks between blocks).
//
// Shared with the stable replay in `imij/tests/fuzz_regression.rs`; imij
// only (no fuzz-only crates).

use imij::__fuzz::minlz::{Decoder, MAX_BLOCK_SIZE, decoded_len};

/// Largest output this target allocates (the block format allows 8 MiB).
pub const MAX_OUT: usize = 4 << 20;
/// Sentinel tail after the output buffer.
pub const SLACK: usize = 64;
/// Sentinel byte.
pub const SENTINEL: u8 = 0xa5;

/// Decoded bytes via `decode_into` into an exactly sized buffer followed by a
/// sentinel tail, or `Err(())`. `None` when the claimed size exceeds
/// [`MAX_OUT`] (not decoded).
pub fn decode_exact(dec: &mut Decoder, data: &[u8]) -> Option<Result<Vec<u8>, ()>> {
    let claimed = match decoded_len(data) {
        Ok(n) => n,
        Err(_) => {
            // A refused header must refuse every route.
            let mut buf = [SENTINEL; 256];
            assert!(
                dec.decode_into(&mut buf, data).is_err(),
                "decode_into accepted a block decoded_len refused"
            );
            assert!(
                buf.iter().all(|&b| b == SENTINEL),
                "refused header wrote output"
            );
            return Some(Err(()));
        }
    };
    assert!(
        claimed <= MAX_BLOCK_SIZE,
        "decoded_len above MAX_BLOCK_SIZE"
    );
    if claimed > MAX_OUT {
        return None;
    }
    let mut buf = vec![SENTINEL; claimed + SLACK];
    let got = dec.decode_into(&mut buf, data);
    assert!(
        buf[claimed..].iter().all(|&b| b == SENTINEL),
        "decode_into wrote past the decoded size"
    );
    Some(match got {
        Ok(n) => {
            assert_eq!(n, claimed, "decode_into length differs from decoded_len");
            buf.truncate(n);
            Ok(buf)
        }
        Err(_) => Err(()),
    })
}

pub fn run(data: &[u8]) {
    let mut dec = Decoder::new();
    let Some(first) = decode_exact(&mut dec, data) else {
        return;
    };

    // A buffer one byte short must be refused without writing past it.
    if let Ok(px) = &first
        && !px.is_empty()
    {
        let mut short = vec![SENTINEL; px.len() - 1];
        assert!(
            dec.decode_into(&mut short, data).is_err(),
            "decode_into accepted a short output buffer"
        );
    }

    // Allocating route into a dirty, differently sized Vec.
    let mut v = vec![0x5c; data.first().copied().unwrap_or(0) as usize * 17];
    let alloc = dec.decode(&mut v, data);
    match (&first, &alloc) {
        (Ok(a), Ok(())) => assert_eq!(a, &v, "decode and decode_into bytes differ"),
        (Err(()), Err(_)) => assert!(v.is_empty(), "failed decode left bytes in dst"),
        _ => panic!("decode and decode_into disagree on success"),
    }

    // Reused decoder (after the above) and a fresh decoder agree.
    let again = decode_exact(&mut dec, data).expect("size checked above");
    assert_eq!(first, again, "reused decoder differs");
    let fresh = decode_exact(&mut Decoder::new(), data).expect("size checked above");
    assert_eq!(first, fresh, "fresh decoder differs");
}

/// Decoded bytes or `Err(())` with a fresh decoder; `None` when the block
/// claims more than [`MAX_OUT`]. Used by the cross-tier checks.
#[allow(dead_code)]
pub fn decode_once(data: &[u8]) -> Option<Result<Vec<u8>, ()>> {
    decode_exact(&mut Decoder::new(), data)
}
