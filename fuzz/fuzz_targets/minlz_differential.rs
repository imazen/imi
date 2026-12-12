#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;

#[allow(dead_code)]
mod block {
    include!("minlz_block_core.rs");
}
mod differential {
    include!("minlz_differential_core.rs");
}

fuzz_target!(|data: &[u8]| {
    differential::run(data);
});
