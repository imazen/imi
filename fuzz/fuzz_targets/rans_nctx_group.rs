#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;

mod nctx {
    include!("rans_nctx_group_core.rs");
}

fuzz_target!(|data: &[u8]| {
    nctx::run(data);
});
