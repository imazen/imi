#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;

mod block {
    include!("minlz_block_core.rs");
}

fuzz_target!(|data: &[u8]| {
    block::run(data);
});
